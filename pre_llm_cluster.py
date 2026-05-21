"""Pre-LLM cluster — skip the Claude call for articles that match an existing story.

Idea: when 4 sources report the same event, we don't need to send all 4 to
Claude. Match via SBERT against the last 24h, inherit classification from the anchor.

Flow:
  1. Encode the new article text via SBERT service (port 8010)
  2. Fetch candidates: latest LOOKBACK_HOURS, have embedding + LLM classification
  3. Compute cosine similarity, find best match
  4. If sim >= THRESHOLD: return anchor → caller inherits classification
  5. Otherwise: return None → caller sends to LLM as usual

Configuration via env vars:
  PRE_LLM_CLUSTER_ENABLED      (default true)
  PRE_LLM_CLUSTER_THRESHOLD    (default 0.78)
  PRE_LLM_CLUSTER_LOOKBACK_HOURS (default 24)
"""
from __future__ import annotations

import logging
import os
from datetime import datetime, timedelta
from typing import Optional, Tuple, Dict, Any

import numpy as np
import pytz
import requests

from models import Article

logger = logging.getLogger("pre_llm_cluster")

SBERT_URL = os.getenv("SBERT_URL", "http://localhost:8010")
THRESHOLD = float(os.getenv("PRE_LLM_CLUSTER_THRESHOLD", "0.78"))
LOOKBACK_HOURS = int(os.getenv("PRE_LLM_CLUSTER_LOOKBACK_HOURS", "24"))
ENABLED = os.getenv("PRE_LLM_CLUSTER_ENABLED", "true").lower() == "true"
MAX_CANDIDATES = int(os.getenv("PRE_LLM_CLUSTER_MAX_CANDIDATES", "2000"))

# Fields that are inherited from the anchor (classification + display)
INHERITED_FIELDS = (
    "action_signal", "relevance_score", "tech_category",
    "customer_impact", "tldr_for_dev", "key_changes", "what_to_do_now",
    "stack_tags", "action_deadline", "main_category_id",
    "group_id",  # SAME cluster as anchor
)


def _encode(text: str) -> Optional[np.ndarray]:
    """Encode text via the SBERT service. Returns a normalized numpy array or None."""
    try:
        r = requests.post(
            f"{SBERT_URL}/embed",
            json={"texts": [text[:2000]]},
            timeout=10,
        )
        r.raise_for_status()
        emb = r.json()["embeddings"][0]
        arr = np.array(emb, dtype=np.float32)
        norm = np.linalg.norm(arr)
        if norm < 1e-9:
            return None
        return arr / norm
    except Exception as e:
        logger.warning(f"SBERT encode failed (graceful fallback to LLM): {e}")
        return None


def _make_text(title: str, content: str) -> str:
    """Build the text to encode — title + content prefix."""
    title = (title or "").strip()
    content = (content or "").strip()
    return f"{title}. {content[:1500]}"


def find_anchor_match(
    title: str,
    content: str,
    session,
) -> Optional[Tuple[Article, float, list]]:
    """Find best matching anchor article within the lookback window.

    Returns (anchor, similarity, embedding_vector) if match >= threshold.
    Otherwise None.

    embedding_vector is returned so the caller can save it on the new article
    without re-encoding.
    """
    if not ENABLED:
        return None

    text = _make_text(title, content)
    if len(text) < 50:
        return None

    new_emb = _encode(text)
    if new_emb is None:
        return None

    cutoff = datetime.now(pytz.UTC) - timedelta(hours=LOOKBACK_HOURS)

    # Only approved + classified articles are valid anchors
    # (don't want to inherit from a "skip" classified or un-classified one)
    candidates = (
        session.query(Article)
        .filter(
            Article.fetched_at >= cutoff,
            Article.embedding_vector.isnot(None),
            Article.action_signal.isnot(None),
            Article.approved == True,  # noqa: E712
        )
        .order_by(Article.fetched_at.desc())
        .limit(MAX_CANDIDATES)
        .all()
    )

    if not candidates:
        return None

    best_sim = 0.0
    best_anchor: Optional[Article] = None
    for c in candidates:
        try:
            c_emb = np.array(c.embedding_vector, dtype=np.float32)
            c_norm = np.linalg.norm(c_emb)
            if c_norm < 1e-9:
                continue
            c_emb = c_emb / c_norm
            sim = float(np.dot(new_emb, c_emb))
            if sim > best_sim:
                best_sim = sim
                best_anchor = c
        except Exception:
            continue

    if best_anchor is not None and best_sim >= THRESHOLD:
        logger.info(
            f"PRE-LLM CLUSTER MATCH: sim={best_sim:.3f} ≥ {THRESHOLD} | "
            f"anchor={best_anchor.id[:8]} ({best_anchor.action_signal}, "
            f"{best_anchor.tech_category}) | new title='{title[:60]}'"
        )
        return best_anchor, best_sim, new_emb.tolist()

    return None


def inherit_classification(anchor: Article) -> Dict[str, Any]:
    """Return classification fields copied from the anchor.

    Caller uses this as **kwargs to Article(...).
    """
    inherited: Dict[str, Any] = {}
    for field in INHERITED_FIELDS:
        inherited[field] = getattr(anchor, field, None)
    # ai_status: mark as inherited
    inherited["ai_status"] = "inherited_from_cluster"
    inherited["status"] = "pending"
    # approved: inherit ANCHOR's flag (if anchor approved → new is also approved)
    inherited["approved"] = bool(anchor.approved)
    return inherited


def make_inherited_article(
    *,
    rss_title: str,
    link: str,
    source: str,
    image_url: Optional[str],
    author: Optional[str],
    original_text: Optional[str],
    embedding: list,
    anchor: Article,
) -> Article:
    """Build an Article with inherited fields from anchor + RSS metadata.

    Title/summary come from the ANCHOR (classified) because it's the same
    story. The new article's RSS title is stored in grouped_original_titles
    for traceability.
    """
    inherited = inherit_classification(anchor)

    grouped_titles = {
        source: [
            {
                "title": rss_title,
                "url": link,
                "added_at": datetime.now(pytz.UTC).isoformat(),
            }
        ]
    }

    # Resolve source name → source_id (Source-table FK).
    from sources_seed import get_source_id_by_name
    from models import db as _db
    source_id = get_source_id_by_name(_db.session, source)

    article = Article(
        title=anchor.title,  # INHERIT title from anchor
        summary=anchor.summary,  # INHERIT English summary
        link=link,
        source_id=source_id,
        grouped_original_titles=grouped_titles,
        sources_tags=f"{source}: {link}",
        image_url=image_url,
        fetched_at=datetime.now(pytz.UTC),
        embedding_vector=embedding,
        author=author,
        original_text=original_text,
        display_tags=anchor.display_tags,
        grouping_tags=anchor.grouping_tags,
        # 0 LLM tokens used — inherited classification
        **inherited,
    )
    return article
