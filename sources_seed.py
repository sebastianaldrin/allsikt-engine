"""Seed the Source-table with curated metadata for all RSS feeds.

Authority scale (drives anchor-selection in article_merger):
  10  : Major vendor's official news + project changelogs (OpenAI, Anthropic,
        WordPress.org core, Cloudflare, GitHub Blog).
  8-9 : Tier-1 tech press (TechCrunch, The Verge, Ars Technica, BBC, Reuters).
  7   : Specialized professional outlets (BleepingComputer, Krebs, The Hacker News,
        SearchEngineJournal).
  6   : Established blogs / community publications (HN, Lobsters, dev.to top).
  5   : Default — generic tech blog or aggregator.
  4   : Personal blogs (Simon Willison, individual contributors).
  3   : Reddit communities — community signals, often low-authority chatter.
  2   : Reddit-as-proxy for vendors that lack official RSS.

is_official:
  True  → first-party source (vendor publishes about its own product).
  False → third-party coverage / community.

When a story is covered by multiple sources, article_merger picks the
highest-authority article as the anchor (preferring is_official on ties).
"""
from __future__ import annotations
import re

# ─────────────────────────────────────────────────────────────────────────
# Curated metadata. Every entry maps display_name (the key in sources.py
# rss_feeds) → metadata dict. Display name is canonical UI label.
# ─────────────────────────────────────────────────────────────────────────

# Slug-style id generator (used when an entry doesn't override it explicitly).
def _slugify(name: str) -> str:
    s = name.lower()
    s = re.sub(r'[^a-z0-9]+', '-', s)
    s = s.strip('-')
    return s


# First-party / vendor publications. On the 'commercial' perspective axis these
# resolve to stance "vendor"; everything else is "independent" (see perspective.py).
# Matched against the display names in sources.py — edit both together.
OFFICIAL_SOURCES = {
    "OpenAI Blog",
    "Hugging Face Blog",
    "Anthropic SDK (Python)",
    "Cloudflare Blog",
    "Fly.io Blog",
    "Let's Encrypt",
    "Vercel Blog",
    "Node.js Releases",
}

# Per-source authority overrides. Sources not listed get DEFAULT_AUTHORITY.
DEFAULT_AUTHORITY = 5

AUTHORITY_OVERRIDES = {
    # First-party release/announcement feeds (high — closest to the source)
    "OpenAI Blog": 9,
    "Node.js Releases": 9,
    "Anthropic SDK (Python)": 8,
    "Cloudflare Blog": 8,
    "Vercel Blog": 8,
    "Let's Encrypt": 8,
    "Hugging Face Blog": 7,
    "Fly.io Blog": 7,

    # Established independent security press
    "Krebs on Security": 8,
    "Bleeping Computer": 7,
    "The Hacker News": 6,

    # Independent / personal (high-signal but one voice)
    "Simon Willison": 5,

    # Community aggregators
    "Hacker News (front page)": 6,
    "Lobsters": 6,
}

# Display-name overrides (clean up jargony source names from the feed config).
# Format: original_key_in_rss_feeds → new_display_name
DISPLAY_NAME_FIXES = {}

# Aliases — historical names so renaming a source doesn't orphan existing rows.
# Format: source_id → list of historical display_name strings.
ALIASES = {}


def build_seed_data():
    """Return list of dicts ready for bulk-insert into Source-table.

    Reads the rss_feeds dict + SOURCE_CATEGORIES from sources.py and merges
    with per-source overrides above.
    """
    from sources import rss_feeds, SOURCE_CATEGORIES

    seeds = []
    seen_ids = set()

    for original_name, rss_url in rss_feeds.items():
        display_name = DISPLAY_NAME_FIXES.get(original_name, original_name)
        source_id = _slugify(display_name)

        if source_id in seen_ids:
            # Collision (unlikely with current set) — append index.
            i = 2
            while f"{source_id}-{i}" in seen_ids:
                i += 1
            source_id = f"{source_id}-{i}"
        seen_ids.add(source_id)

        category = SOURCE_CATEGORIES.get(original_name)
        is_official = original_name in OFFICIAL_SOURCES
        authority = AUTHORITY_OVERRIDES.get(original_name, DEFAULT_AUTHORITY)
        # is_official → +2 authority bonus (capped at 10)
        if is_official:
            authority = min(10, authority + 2 if authority < 8 else authority)

        # Aliases include the original name so historical articles fetched
        # under that name can be relinked via fallback lookup.
        aliases = list(ALIASES.get(source_id, []))
        if original_name != display_name and original_name not in aliases:
            aliases.append(original_name)

        seeds.append({
            "id":           source_id,
            "display_name": display_name,
            "rss_url":      rss_url,
            "category":     category,
            "is_official":  is_official,
            "authority":    authority,
            "aliases":      aliases,
            "description":  None,
        })

    return seeds


def seed_database(session):
    """Idempotent seed: inserts new sources, updates existing on display_name/
    authority changes. Safe to re-run after sources.py edits."""
    from models import Source

    seeds = build_seed_data()
    inserted = 0
    updated = 0

    for s in seeds:
        existing = session.query(Source).filter_by(id=s["id"]).first()
        if existing:
            existing.display_name = s["display_name"]
            existing.rss_url      = s["rss_url"]
            existing.category     = s["category"]
            existing.is_official  = s["is_official"]
            existing.authority    = s["authority"]
            existing.aliases      = s["aliases"]
            updated += 1
        else:
            session.add(Source(**s))
            inserted += 1

    session.commit()
    return {"inserted": inserted, "updated": updated, "total": len(seeds)}


# ─────────────────────────────────────────────────────────────────────────
# Lookup helper used by tasks.py and other callers that have a source-name
# string (from RSS-fetcher) and need the corresponding Source.id.
# ─────────────────────────────────────────────────────────────────────────

_lookup_cache = None


def get_source_id_by_name(session, name: str) -> str | None:
    """Resolve a source name (current display_name or historical alias) to
    Source.id. Cached per-process; call invalidate_cache() after seed-rerun."""
    global _lookup_cache
    if _lookup_cache is None:
        _build_lookup_cache(session)
    return _lookup_cache.get(name)


def _build_lookup_cache(session):
    global _lookup_cache
    from models import Source
    _lookup_cache = {}
    for s in session.query(Source).all():
        _lookup_cache[s.display_name] = s.id
        for alias in (s.aliases or []):
            _lookup_cache[alias] = s.id


def invalidate_cache():
    global _lookup_cache
    _lookup_cache = None


if __name__ == "__main__":
    # CLI: python sources_seed.py — seeds the DB.
    import sys, os
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from dotenv import load_dotenv
    load_dotenv()
    from flask import Flask
    from models import db
    from config import Config

    app = Flask(__name__)
    app.config.from_object(Config)
    db.init_app(app)

    with app.app_context():
        result = seed_database(db.session)
        print(f"Seed result: {result}")
