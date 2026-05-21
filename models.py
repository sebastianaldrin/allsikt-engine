"""Data model for Allsikt Engine.

Three tables drive the pipeline:
  - Source   : a feed (RSS or scraped). `authority` weights anchor-selection
               when several sources cover the same story.
  - Article  : the central unit. Carries clustering state (embeddings, group_id,
               grouped_original_titles) and classification output (action_signal,
               relevance_score, tech_category, ...).
  - MergeLog : audit trail for the merger's decisions.
  - MainCategory : the category taxonomy (reused as tech_category labels).

This is the *engine* schema — there is no User / billing / multi-tenant model
here. Those belong to a product built on top of the engine.
"""
from datetime import datetime
import uuid

import pytz
from flask_sqlalchemy import SQLAlchemy
from sqlalchemy import Column, String, Text, Boolean, ForeignKey, DateTime, Integer, JSON, select
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.ext.hybrid import hybrid_property
from sqlalchemy.types import TypeDecorator

db = SQLAlchemy()


class TZDateTime(TypeDecorator):
    """Always store tz-aware UTC; return tz-aware UTC."""
    impl = DateTime
    cache_ok = True

    def process_bind_param(self, value, dialect):
        if value is not None:
            if not value.tzinfo:
                raise ValueError("tzinfo is required")
            return value.astimezone(pytz.UTC)
        return value

    def process_result_value(self, value, dialect):
        if value is not None:
            return value.replace(tzinfo=pytz.UTC)
        return value


class MainCategory(db.Model):
    __tablename__ = "main_categories"
    id = db.Column(db.String(36), primary_key=True, default=lambda: str(uuid.uuid4()))
    name = db.Column(db.String(255), unique=True, nullable=False)
    articles = db.relationship("Article", back_populates="main_category")


class Source(db.Model):
    """A content source (RSS feed or scraped site).

    `authority` (1-10) drives anchor-selection in the merger: when multiple
    sources cover the same story, the highest-authority article becomes the
    canonical anchor. `is_official` marks first-party sources (vendor blogs,
    project changelogs) and gives them an authority bonus.
    """
    __tablename__ = "sources"
    id = Column(String(64), primary_key=True)         # slug, e.g. "openai-blog"
    display_name = Column(String(255), nullable=False)
    rss_url = Column(String(500))
    category = Column(String(40))                     # default category for this source
    is_official = Column(Boolean, default=False)
    authority = Column(Integer, default=5)            # 1-10 anchor weight
    stance = Column(String(32), nullable=True)        # perspective-comparison axis (see perspective.py)
    aliases = Column(JSON, default=list)              # historical names (for renames)
    description = Column(Text)
    created_at = Column(TZDateTime, default=lambda: datetime.now(pytz.UTC))

    articles = db.relationship("Article", back_populates="source_obj",
                               foreign_keys="Article.source_id")

    def __repr__(self):
        return f"<Source(id='{self.id}', display='{self.display_name}', auth={self.authority})>"


class Article(db.Model):
    __tablename__ = "articles"

    id = Column(String(36), primary_key=True, default=lambda: str(uuid.uuid4()))
    title = Column(String(255))
    original_titles = Column(JSON)
    grouped_original_titles = Column(JSON)       # {source: [{title,url,summary,added_at}]}
    summary = Column(Text)
    analysis = Column(Text)                      # optional deep analysis (merger-generated)
    image_url = Column(String(255))
    fetched_at = Column(DateTime(timezone=True), default=lambda: datetime.now(pytz.UTC))
    last_updated = Column(DateTime(timezone=True), default=lambda: datetime.now(pytz.UTC),
                          onupdate=lambda: datetime.now(pytz.UTC))
    display_tags = Column(Text)
    grouping_tags = Column(Text)
    main_category_id = db.Column(db.String(36), db.ForeignKey("main_categories.id"))
    main_category = db.relationship("MainCategory", back_populates="articles")
    category_motivation = db.Column(db.Text)
    sources_tags = Column(Text)                  # "Source: URL, ..." append-only
    link = Column(String(255), unique=True)
    approved = Column(Boolean, default=False)
    excluded = Column(Boolean, default=False)
    group_id = Column(String(36), default=lambda: str(uuid.uuid4()))

    # Canonical source (FK). Article.source stays a hybrid_property for
    # backwards-compat with code that reads it as a display string.
    source_id = Column(String(64), ForeignKey("sources.id"), index=True)
    source_obj = db.relationship("Source", back_populates="articles",
                                 foreign_keys=[source_id])
    source_criticism = Column(JSON, nullable=True)   # optional per-source notes

    version = Column(Integer, default=1)
    status = Column(String(20), default="pending")
    update_data = Column(JSON, nullable=True)
    has_unreviewed_updates = Column(Boolean, default=False)
    clicks = Column(Integer, default=0)

    # ─── ML / RAG state ───
    ai_status = db.Column(db.String(20), default="unprocessed")
    ai_score = db.Column(db.Float, nullable=True)
    embedding_vector = db.Column(JSON, nullable=True)
    related_articles_ids = db.Column(JSON, nullable=True)
    context_data = db.Column(JSON, nullable=True)
    sentiment_label = db.Column(db.String(20), nullable=True)
    sentiment_score = db.Column(db.Float, nullable=True)
    slug = db.Column(db.String(180), unique=True, index=True, nullable=True)

    # ─── Classification output (set by the LLM + classifiers) ───
    action_signal = db.Column(db.String(30), nullable=True, index=True)   # urgent|release|next-sprint|good-to-know|skip
    relevance_score = db.Column(db.Integer, nullable=True, index=True)     # 0-10
    tech_category = db.Column(db.String(40), nullable=True, index=True)
    tldr_for_dev = db.Column(db.String(320), nullable=True)              # one-line takeaway for a developer
    key_changes = db.Column(JSON, nullable=True)
    what_to_do_now = db.Column(db.Text, nullable=True)
    stack_tags = db.Column(JSON, nullable=True)                          # detected tech (regex)
    action_deadline = db.Column(db.DateTime(timezone=True), nullable=True, index=True)
    source_language = db.Column(db.String(8), nullable=True)
    # Optional audience-segment hint from the LLM (generic JSON; safe to ignore).
    customer_impact = db.Column(JSON, nullable=True)
    original_text = db.Column(db.Text, nullable=True)
    author = db.Column(db.String(255), nullable=True)
    enrichment = db.Column(JSON, nullable=True)                          # GitHub stars, npm downloads, etc.

    __table_args__ = (
        db.Index("idx_article_status", "status"),
        db.Index("idx_article_approved", "approved"),
        db.Index("idx_article_action_signal", "action_signal"),
        db.Index("idx_article_tech_category", "tech_category"),
    )

    def __init__(self, **kwargs):
        if "fetched_at" not in kwargs:
            kwargs["fetched_at"] = datetime.now(pytz.UTC)
        super().__init__(**kwargs)

    @hybrid_property
    def source(self):
        return self.source_obj.display_name if self.source_obj else None

    @source.expression
    def source(cls):
        return select(Source.display_name).where(Source.id == cls.source_id).scalar_subquery()

    @property
    def source_label(self):
        """Never-None source string, safe for use as a JSON key."""
        if self.source_obj:
            return self.source_obj.display_name
        if self.source_id:
            from sqlalchemy.orm import object_session
            sess = object_session(self)
            if sess:
                src = sess.query(Source).filter_by(id=self.source_id).first()
                if src:
                    return src.display_name
        return "unknown"

    def increment_version(self):
        self.version = (self.version or 1) + 1
        self.last_updated = datetime.now(pytz.UTC)
        return self.version

    def __repr__(self):
        return f"<Article(id={self.id}, title='{self.title}')>"


class MergeLog(db.Model):
    """Audit trail for the merger — every arbiter decision + performed merge."""
    __tablename__ = "merge_log"

    id = Column(String(36), primary_key=True, default=lambda: str(uuid.uuid4()))
    created_at = Column(DateTime(timezone=True), default=lambda: datetime.now(pytz.UTC), index=True)
    decision = Column(String(20), nullable=False)   # merge|skip|auto_merge_high_score|auto_skip_low_score|rollback|auto_approve
    score = Column(db.Float, nullable=True)
    arbiter_used = Column(Boolean, default=False)
    arbiter_model = Column(String(100), nullable=True)
    arbiter_response_raw = Column(Text, nullable=True)
    arbiter_decision = Column(String(10), nullable=True)   # YES|NO|ERROR
    anchor_id = Column(String(36), nullable=True)
    anchor_was_approved = Column(Boolean, default=False)
    absorbed_ids = Column(JSON, nullable=True)
    final_source_count = Column(Integer, nullable=True)
    notes = Column(Text, nullable=True)

    def __repr__(self):
        return f"<MergeLog {self.decision} anchor={self.anchor_id} at {self.created_at}>"


def format_datetime(value, fmt="%Y-%m-%d %H:%M:%S", tz="UTC"):
    if value is None:
        return ""
    local_tz = pytz.timezone(tz)
    if value.tzinfo is None:
        value = pytz.UTC.localize(value)
    return value.astimezone(local_tz).strftime(fmt)


def init_db(db_engine_or_app):
    if hasattr(db_engine_or_app, "app_context"):
        with db_engine_or_app.app_context():
            db.create_all()
    else:
        db.metadata.create_all(bind=db_engine_or_app)


def setup_database(app):
    print("Initializing database...")
    init_db(app)
    print("Database setup complete.")
