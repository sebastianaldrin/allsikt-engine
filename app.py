"""Allsikt Engine — minimal serving API.

Exposes the engine's output as JSON. No auth, no templates, no billing —
this is the read layer over the pipeline's database. Build your own UI or
product on top of it.

Routes:
  GET /health                  liveness + db check
  GET /feed                    ranked, deduplicated, approved articles
  GET /article/<id>            single article (by id or slug)
  GET /api/search?q=           text search across title/summary/tldr/tags
  GET /api/categories          the category taxonomy with counts
"""
import os
from datetime import datetime, timedelta

import pytz
from flask import Flask, jsonify, request
from sqlalchemy import or_, desc, func

from config import Config
from models import db, Article, MainCategory

app = Flask(__name__)
app.config.from_object(Config)
app.config["SQLALCHEMY_DATABASE_URI"] = Config.SQLALCHEMY_DATABASE_URI
app.config["SQLALCHEMY_ENGINE_OPTIONS"] = {
    "pool_pre_ping": True,
    "pool_recycle": 1200,
}
db.init_app(app)


def _article_json(a, full=False):
    out = {
        "id": a.id,
        "slug": a.slug,
        "title": a.title,
        "tldr": a.tldr_for_dev,
        "summary": (a.summary or "")[:280] if not full else a.summary,
        "source": a.source_label,
        "link": a.link,
        "fetched_at": a.fetched_at.isoformat() if a.fetched_at else None,
        "tech_category": a.tech_category,
        "action_signal": a.action_signal,
        "relevance_score": a.relevance_score,
        "tags": a.display_tags,
        "stack_tags": a.stack_tags or [],
    }
    if full:
        ctx = a.context_data if isinstance(a.context_data, dict) else {}
        out.update({
            "analysis": a.analysis,
            "key_changes": a.key_changes or [],
            "what_to_do_now": a.what_to_do_now,
            "grouped_original_titles": a.grouped_original_titles or {},
            "sources_tags": a.sources_tags,
            "version": a.version,
            "last_updated": a.last_updated.isoformat() if a.last_updated else None,
            # How sources of different stances framed the story (if enabled).
            "perspective": ctx.get("perspective_comparison"),
            "historical_analysis": ctx.get("historical_analysis"),
        })
    return out


@app.route("/health")
def health():
    try:
        db.session.execute(db.text("SELECT 1"))
        return jsonify({"status": "ok"}), 200
    except Exception as e:
        return jsonify({"status": "error", "detail": str(e)[:200]}), 500


@app.route("/feed")
def feed():
    """Ranked, deduplicated, approved articles from the last N days."""
    days = request.args.get("days", 7, type=int)
    category = request.args.get("category")
    signal = request.args.get("signal")
    page = request.args.get("page", 1, type=int)
    per_page = min(request.args.get("per_page", 30, type=int), 100)

    since = datetime.now(pytz.UTC) - timedelta(days=days)
    q = Article.query.filter(
        Article.approved == True,        # noqa: E712
        Article.excluded == False,       # noqa: E712
        Article.fetched_at >= since,
    )
    if category:
        q = q.filter(Article.tech_category == category)
    if signal:
        q = q.filter(Article.action_signal == signal)

    # Priority sort: urgent first, then relevance, then recency.
    signal_rank = db.case(
        (Article.action_signal == "urgent", 0),
        (Article.action_signal == "claude-update", 1),
        (Article.action_signal == "release", 1),
        (Article.action_signal == "next-sprint", 2),
        (Article.action_signal == "good-to-know", 3),
        else_=4,
    )
    q = q.order_by(signal_rank, desc(Article.relevance_score), desc(Article.fetched_at))

    total = q.count()
    items = q.offset((page - 1) * per_page).limit(per_page).all()
    return jsonify({
        "total": total,
        "page": page,
        "per_page": per_page,
        "items": [_article_json(a) for a in items],
    })


@app.route("/article/<article_id>")
def article(article_id):
    a = Article.query.filter(
        or_(Article.id == article_id, Article.slug == article_id, Article.group_id == article_id)
    ).first()
    if not a:
        return jsonify({"error": "not found"}), 404
    return jsonify(_article_json(a, full=True))


@app.route("/api/search")
def search():
    q = (request.args.get("q") or "").strip()
    if len(q) < 2:
        return jsonify({"results": [], "query": q})
    like = f"%{q}%"
    rows = Article.query.filter(
        Article.excluded == False,       # noqa: E712
        or_(
            Article.title.ilike(like),
            Article.summary.ilike(like),
            Article.tldr_for_dev.ilike(like),
            Article.display_tags.ilike(like),
        ),
    ).order_by(desc(Article.fetched_at)).limit(30).all()
    return jsonify({"query": q, "count": len(rows), "results": [_article_json(a) for a in rows]})


@app.route("/api/categories")
def categories():
    since = datetime.now(pytz.UTC) - timedelta(days=7)
    rows = (
        db.session.query(Article.tech_category, func.count(Article.id))
        .filter(Article.approved == True, Article.excluded == False,  # noqa: E712
                Article.fetched_at >= since)
        .group_by(Article.tech_category)
        .all()
    )
    return jsonify({"categories": {c: n for c, n in rows if c}})


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5500))
    with app.app_context():
        db.create_all()
    app.run(host=os.environ.get("HOST", "127.0.0.1"), port=port)
