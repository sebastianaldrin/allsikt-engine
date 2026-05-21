"""
SEO helpers for Allsikt: slug generation, structured data, meta tags.
"""
from __future__ import annotations
import os
from slugify import slugify


SITE_URL = os.getenv("SITE_URL", "http://localhost:5500")


def generate_article_slug(title: str, group_id: str, max_len: int = 160) -> str:
    """Generate SEO-friendly slug from title + group_id.

    Format: "<slugified-title>-<group_id[:8]>"
    Example:
      title="Manchester City to FA Cup final"
      group_id="c31be188-4ed7-..."
      → "manchester-city-to-fa-cup-final-c31be188"

    The suffix (8 chars of UUID) guarantees uniqueness without collisions and
    can be looked up in DB even if the title changes later.

    Slugify config:
      - lowercase: True (default)
      - separator: '-'
      - max_length: 150 (leaves room for -<8 chars>)
      - transliterates common accented characters (å->a, ö->o, ü->u, ...)
    """
    if not title:
        title = "artikel"

    # Transliterate accented characters (slugify alone would drop them)
    SWEDISH_REPLACEMENTS = [
        ('å', 'a'), ('Å', 'a'),
        ('ä', 'a'), ('Ä', 'a'),
        ('ö', 'o'), ('Ö', 'o'),
        ('é', 'e'), ('É', 'e'),
        ('ü', 'u'), ('Ü', 'u'),
    ]

    title_slug = slugify(
        title,
        max_length=max_len - 9,  # -9 for "-<8 chars suffix>"
        word_boundary=True,
        separator='-',
        lowercase=True,
        replacements=SWEDISH_REPLACEMENTS,
    )

    if not title_slug:
        title_slug = "artikel"

    # Fail-fast: never generate a "00000000" placeholder suffix. Callers must
    # pass a real group_id. If they don't, raise so the bug is visible at the
    # callsite instead of silently producing collision-prone slugs.
    if not group_id:
        raise ValueError(
            "generate_article_slug requires a non-empty group_id "
            "(prevents the legacy '-00000000' placeholder bug)"
        )
    # Add first 8 chars of group_id for uniqueness
    suffix = str(group_id).replace("-", "")[:8]
    return f"{title_slug}-{suffix}"


def article_canonical_url(article) -> str:
    """Build canonical URL for an article."""
    if getattr(article, 'slug', None):
        return f"{SITE_URL}/artikel/{article.slug}"
    # Fallback: old format
    return f"{SITE_URL}/article/{article.group_id}"


def truncate_for_meta(text: str, max_len: int = 155) -> str:
    """Trim text to meta-description max length, cut on word boundary."""
    if not text:
        return ""
    text = text.strip()
    if len(text) <= max_len:
        return text
    truncated = text[:max_len].rsplit(' ', 1)[0]
    return truncated + "…"
