import random
import uuid
from pathlib import Path
from email.utils import parsedate_to_datetime

import requests
import feedparser
from datetime import datetime, timedelta
import pytz
from redis import Redis
from rq import Queue
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from llm_client import make_client as _make_llm
import re
import time
import json
from article_grouping import get_or_create_main_category
from sources import SOURCE_CATEGORIES

from fetch_queue_handler import queue_feed_fetch, queue_1_items, queue_2_items, queue_3_items, queue_4_items

# Pre-LLM cluster — defensive import so the fetch pipeline doesn't break if
# pre_llm_cluster.py has problems.
try:
    from pre_llm_cluster import find_anchor_match, make_inherited_article, ENABLED as PRE_LLM_CLUSTER_ENABLED
except Exception as _e:
    print(f"WARN: pre_llm_cluster import failed ({_e}). Pre-cluster disabled.")
    PRE_LLM_CLUSTER_ENABLED = False
    def find_anchor_match(*args, **kwargs): return None
    def make_inherited_article(*args, **kwargs): raise RuntimeError("pre_llm_cluster unavailable")

# Source-pinned categories: for some sources you want the source's declared
# category to win over the LLM's content-based guess (e.g. a dedicated security
# feed should always be "security"). List those categories here; empty by
# default so the LLM's per-article category is authoritative.
_SOURCE_PINNED_CATEGORIES: set = set()

def _override_category_by_source(source: str, ai_category: str) -> str:
    """Return the source's default category if it's in the pinned set, else the LLM category."""
    if not source:
        return ai_category
    source_default = (SOURCE_CATEGORIES.get(source) or "").lower().strip()
    if source_default and source_default in _SOURCE_PINNED_CATEGORIES:
        return source_default
    return ai_category
from models import Article
from queue_handler import queue_article
from utils import chat_gpt, get_source_criticism
from config import config
from constants import (
    MAX_ARTICLES_PER_FEED,
    MAX_TOTAL_ARTICLES,
    MAX_CONTENT_LENGTH,
    MAX_URL_LENGTH,
    MAX_TITLE_LENGTH,
    MAX_SUMMARY_LENGTH, TIME_WINDOW_HOURS, MAX_QUEUE_SIZE, MAIN_CATEGORY_TAGS
)

# Define the model to use for single article processing
# Initialize the client
client = _make_llm()

# Define the model string (env-driven; default to a serverless model on Together)
import os as _os
SINGLE_ARTICLE_MODEL = _os.getenv("LLM_MODEL", "openai/gpt-oss-120b")


# Shared engine + sessionmaker — avoids creating 138× engines/run
_shared_engine = None
_shared_session_factory = None


def _get_session_factory():
    """Return a cached SessionLocal to avoid engine-pool exhaustion."""
    global _shared_engine, _shared_session_factory
    if _shared_session_factory is None:
        _shared_engine = create_engine(
            config.SQLALCHEMY_DATABASE_URI,
            pool_pre_ping=True,
            pool_size=10,
            max_overflow=20,
        )
        _shared_session_factory = sessionmaker(bind=_shared_engine)
    return _shared_session_factory

def get_with_retries(url, max_retries=3):
    """Simple retry mechanism for fetching URLs"""
    headers = {
        'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/58.0.3029.110 Safari/537.36'
    }

    for attempt in range(max_retries):
        try:
            response = requests.get(url, headers=headers, timeout=30)
            response.raise_for_status()
            return response
        except Exception as e:
            if attempt == max_retries - 1:
                print(f"Failed to fetch {url} after {max_retries} attempts: {e}")
                return None
            time.sleep(2 ** attempt)  # Exponential backoff

def fetch_from_rss_endpoint(source, url):
    """Fetch articles from RSS endpoint with full content.

    Fallback: if RSS fails/is missing and the source matches an HTML scraper config,
    try scraping the blog index instead.
    """
    try:
        print(f"\nFetching from RSS endpoint: {url}")
        # Fetch RSS content via requests with timeout — feedparser.parse(url)
        # has no timeout param and can hang forever on dead servers.
        try:
            rss_resp = requests.get(
                url,
                timeout=20,
                headers={"User-Agent": "Mozilla/5.0 (Allsikt-Allsikt RSS Fetcher)"},
            )
            rss_resp.raise_for_status()
            feed = feedparser.parse(rss_resp.content)
        except requests.exceptions.RequestException as e:
            print(f"  RSS fetch failed for {source}: {type(e).__name__}: {e}")
            feed = feedparser.parse(b"")  # Empty feed → falls into the fallback below

        if not feed.entries:
            print(f"No entries found in feed: {source}")
            # FALLBACK: HTML scraping
            try:
                from html_scraper import is_scrapable, scrape_to_feedparser_format
                if is_scrapable(source):
                    print(f"  → Trying HTML-scrape for {source}...")
                    scraped = scrape_to_feedparser_format(source)
                    if scraped and scraped.get("entries"):
                        print(f"  ✓ Scraped {len(scraped['entries'])} entries from {source}")
                        # Build a feedparser-like object
                        class _FakeFeed:
                            def __init__(self, d):
                                self.entries = [_FakeEntry(e) for e in d["entries"]]
                                self.feed = type("F", (), {"get": lambda s, k, default=None: d["feed"].get(k, default), "title": d["feed"].get("title", source)})()
                        class _FakeEntry:
                            def __init__(self, d):
                                for k, v in d.items(): setattr(self, k, v)
                            def get(self, k, default=None): return getattr(self, k, default)
                        feed = _FakeFeed(scraped)
                    else:
                        return None
                else:
                    return None
            except Exception as scrape_err:
                print(f"  ✗ HTML scrape failed: {scrape_err}")
                return None
        
        # Calculate cutoff time (24 hours ago)
        cutoff_time = datetime.now(pytz.UTC) - timedelta(hours=TIME_WINDOW_HOURS)
        
        # Process entries to match expected format
        entries = []
        seen_urls = set()
        
        print(f"Found {len(feed.entries)} entries in feed")
        
        for entry in feed.entries:
            # Extract entry URL
            entry_url = entry.get('link')
            if not entry_url or entry_url in seen_urls:
                continue
                
            seen_urls.add(entry_url)
            
            # Parse publication date.
            # NOTE: feedparser's `published_parsed` is ALWAYS UTC according to its docs
            # (feedparser converts tz-info in raw RSS to UTC before struct_time).
            # BUT: if the feed lacks tz-info in `published`, feedparser falls back
            # to naive UTC — so this .replace(tzinfo=UTC) is then a correct assumption.
            # For the `published` string (without _parsed), we use dateutil.parse which
            # respects tz-info in the string (or defaults to UTC if missing).
            pub_date = None
            if 'published_parsed' in entry and entry.published_parsed:
                pub_date = datetime(*entry.published_parsed[:6]).replace(tzinfo=pytz.UTC)
            elif 'published' in entry:
                try:
                    pub_date = parse_date(entry.published)
                    # Ensure tz-aware
                    if pub_date and pub_date.tzinfo is None:
                        pub_date = pub_date.replace(tzinfo=pytz.UTC)
                except Exception as e:
                    print(f"  Date parse failed for {entry.get('link', '?')}: {e}")
                    pub_date = None
                
            # Skip if entry is too old or has no date
            if not pub_date or pub_date < cutoff_time:
                print(f"Skipping old entry from {pub_date}")
                continue
                
            # Extract full content from content:encoded
            content = None
            if hasattr(entry, 'content') and entry.content:
                content = entry.content[0].value
            elif hasattr(entry, 'content_encoded'):
                content = entry.content_encoded
            elif hasattr(entry, 'summary'):
                content = entry.summary
                
            # #13 Author from RSS (if present)
            author = entry.get('author') or entry.get('dc_creator') or None
            if author and isinstance(author, str):
                author = author.strip()[:255]
            else:
                author = None

            # #12 Original text — strip HTML from content for deeper RAG
            original_text = None
            if content:
                try:
                    text_only = re.sub(r'<[^>]+>', ' ', content)
                    text_only = re.sub(r'\s+', ' ', text_only).strip()
                    original_text = text_only[:20000]  # cap
                except Exception:
                    original_text = None

            # FALLBACK: if RSS gave us metadata-only content (HN/Reddit link-share,
            # truncated excerpts, etc.), fetch the actual article URL and extract
            # body. Without this, the LLM hallucinates summaries from training data.
            if not original_text or len(original_text) < MIN_CONTENT_CHARS:
                try:
                    from html_scraper import extract_article_body
                    scraped = extract_article_body(entry_url, min_chars=MIN_CONTENT_CHARS)
                    if scraped:
                        original_text = scraped
                        # Mirror into content for downstream code that reads `content`
                        content = scraped
                        print(f"  ✓ Scraped body for thin entry: {entry_url[:80]} ({len(scraped)} chars)")
                except Exception as e:
                    print(f"  ✗ Scrape fallback failed for {entry_url[:80]}: {e}")

            # Create entry with pre-extracted content
            entry_data = {
                'title': entry.title,
                'link': entry_url,
                'published': pub_date.isoformat() if pub_date else datetime.now(pytz.UTC).isoformat(),
                'content': content,  # Full pre-scraped content
                'media_content': [],
                'author': author,
                'original_text': original_text,
            }
            
            # Add image if available
            if hasattr(entry, 'media_content'):
                entry_data['media_content'] = entry.media_content
            elif hasattr(entry, 'media_thumbnail'):
                entry_data['media_content'] = [{'url': thumb.get('url')} for thumb in entry.media_thumbnail]
            elif hasattr(entry, 'enclosures') and entry.enclosures:
                for enclosure in entry.enclosures:
                    if hasattr(enclosure, 'type') and 'image' in enclosure.type:
                        entry_data['media_content'].append({'url': enclosure.href})
            
            entries.append(entry_data)
            print(f"Added entry: {entry.title} from {pub_date}")
            
        print(f"Processed {len(entries)} entries from {source}")
        
        return {
            'entries': entries,
            'feed_info': {'title': feed.feed.get('title', source)},
            'source': source,
            'fetched_at': datetime.now(pytz.UTC).isoformat()
        }
    except Exception as e:
        print(f"Error fetching feed {source} from {url}: {e}")
        return None


# The system context that frames every classification. The audience is
# configurable via ENGINE_PERSONA (config.py / .env) so the same engine can
# curate for any tech audience — a SaaS team, an MSP, a security desk, etc.
from config import config as _engine_config

SYSTEM_CONTEXT = f"""\
You are analysing dev/tech news for {_engine_config.ENGINE_PERSONA}.

Classify each article from that audience's perspective: what do they need to
know, and how urgently should they act?

TECH_CATEGORIES (pick the single best fit): ai-dev, ai-creative, devops,
backend, frontend, data-stack, mobile, gamedev, security, hosting, e-commerce,
compliance, ux, seo, ads, cms, other

action_signal categories (priority order — first match wins):
- "urgent"        : CVE, RCE, zero-day, active exploitation, security patch, breaking change in a production stack, regulatory enforcement.
- "claude-update" : ANY major LLM / AI-dev change — model release/update (Claude, GPT, Gemini, Llama, Mistral, DeepSeek, Qwen, Grok...), SDK/API change, MCP/tool-protocol change, agent-framework or AI dev-tool release (Cursor, Windsurf, Aider...). Overrides next-sprint when AI-related.
- "release"       : NEW non-AI product/tool launch or first major (v1.0+) release of a notable product. NOT incremental bumps (next-sprint). NOT AI (claude-update).
- "next-sprint"   : Major version with breaking changes in an EXISTING widely-used tool (a framework major, a language LTS, a DB major) — goes into the sprint backlog.
- "good-to-know"  : Trends, case studies, strategy, industry news, opinions, tutorials with real value.
- "skip"          : Hype, "X is dead", basic tutorials, personal stories, marketing fluff, irrelevant.

Special rule for tech_category: a SECURITY incident in any tool is "security"
(not the tool's normal category). A FEATURE/release of an e-commerce platform is "e-commerce".

customer_impact is an optional free-form list of audience segments this affects
(e.g. ["backend", "security"]) or ["none"]. It is advisory only.
"""


def _parse_json_block(text):
    """Extract a JSON object from LLM output even if it's wrapped in markdown."""
    import json as _json
    text = text.strip()
    # Strip markdown fences
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*", "", text)
        text = re.sub(r"\s*```\s*$", "", text)
    # Find first {...} block
    m = re.search(r"\{.*\}", text, re.DOTALL)
    if not m:
        return None
    try:
        return _json.loads(m.group(0))
    except _json.JSONDecodeError:
        return None


def _try_repair_json_array(text: str) -> str | None:
    """Best-effort repair of malformed JSON arrays from LLM output.

    Common gpt-oss-20b bug: produces `...,"valid":true]}` (closing array+object
    swapped) instead of `...,"valid":true}]`. Try to detect and fix.
    """
    import json as _json
    if not text:
        return None
    # Already valid?
    try:
        _json.loads(text)
        return text
    except _json.JSONDecodeError:
        pass

    # Bug 1: ends with ]} instead of }] (object-array confusion at the end)
    if text.rstrip().endswith("]}"):
        candidate = text.rstrip()[:-2] + "}]"
        try:
            _json.loads(candidate)
            return candidate
        except _json.JSONDecodeError:
            pass

    # Bug 2: trailing commas before ] or }
    candidate = re.sub(r",(\s*[\]}])", r"\1", text)
    try:
        _json.loads(candidate)
        return candidate
    except _json.JSONDecodeError:
        pass

    # Bug 3: dangling open quote at the end (truncation)
    if text.count('"') % 2 == 1:
        candidate = text.rstrip().rstrip(",") + '"]}'
        try:
            _json.loads(candidate)
            return candidate
        except _json.JSONDecodeError:
            pass

    return None


def process_with_gpt(contents, together_client, session):
    """Process a batch of article contents — Allsikt version.

    Output per article: dict with allsikt fields (action_signal/relevance_score/
    customer_impact/tldr_for_dev/tech_category/key_changes/what_to_do_now) +
    title/summary/display_tags in English.

    The source text does NOT need to be translated — the LLM produces an English
    title/summary directly regardless of source language.
    """
    model = SINGLE_ARTICLE_MODEL

    base_prompt = SYSTEM_CONTEXT + """

TASK:
For each article, return STRICT JSON. No code blocks. No markdown.

ALL articles get FULL TREATMENT. Every article needs a complete summary,
tldr_for_dev, key_changes, and what_to_do_now — regardless of action_signal.

SUMMARY REQUIREMENTS (summary) — applies to EVERY article:
- 6-10 sentences spread across 2-3 paragraphs (line breaks via \\n\\n)
- EVERY specific detail from the source MUST be mentioned: version numbers,
  feature names, dates, named services/products, numbers
- Explain WHAT changed, not just THAT something changed
- If the source lists 5 new features — name them all, concisely
- Write like a colleague who has actually read the article, not an editorial

EXAMPLE — BAD summary:
"Google has launched version 24 of the Google Ads API, a major release
with dozens of updates. The changes cover Demand Gen, travel feeds,
conversion types, shopping, reporting, videos and more."

EXAMPLE — GOOD summary for the same article:
"Google Ads API v24 is out (10 May 2026) and includes three breaking
changes developers must handle by 1 July. Demand Gen campaigns now have
separate asset management from search campaigns, conversion_value_rules
has new syntax (the old one is being deprecated), and travel feeds now
use the new TravelGoalCriterion structure instead of manual categorisation.

Among the new features are shopping feeds that can include 3D models
(gltf format), conversion_action_type gets 4 new enum values for app
attribution, and reporting can now aggregate per asset_group_listing_filter.
Video campaigns now support YouTube Shorts as a primary ad placement."

LANGUAGE RULES (applies to tldr_for_dev, key_changes, what_to_do_now):
FORBIDDEN — none of these words/phrases:
- "review", "consider", "take a closer look", "discuss", "investigate",
  "reflect on", "be aware of", "keep an eye out", "note that",
  "make sure to", "be prepared", "may be worth", "take into account"

REQUIRED — every action MUST:
- Start with an imperative verb: Patch, Bump, Test, Migrate, Notify,
  Check, Enable, Disable, Contact, Review, Replace, Configure, Log, Measure
- Be CONCRETE (what/where/when), not abstract advice
- Include version or deadline if relevant

KEY_CHANGES REQUIREMENT: 4-8 points (not 2). Specific facts, not generic category names.
BAD:  ["Demand Gen", "Travel feeds", "Conversion types"]
GOOD: ["Demand Gen gets separate asset management from search",
       "TravelGoalCriterion replaces manual travel-feed categorisation",
       "conversion_value_rules has new syntax — old one deprecated 1 July",
       "Shopping feeds support 3D models (gltf)",
       "Video campaigns support YouTube Shorts as ad placement"]

Return ONE JSON array where each element is:
{
  "title": "<English title, max 200 chars>",
  "summary": "<English 6-10 sentence summary, 2-3 paragraphs with line breaks>",
  "tags": ["tag1", "tag2", "tag3", "tag4", "tag5"],
  "tech_category": "<one of TECH_CATEGORIES>",
  "action_signal": "<urgent|claude-update|next-sprint|good-to-know|skip>",
  "relevance_score": <int 0-10>,
  "customer_impact": ["..."],
  "tldr_for_dev": "<1-2 sentences, max 280 chars — CONCRETE, start with a verb if it's an action>",
  "key_changes": ["4-8 specific factual points"],
  "what_to_do_now": "<CONCRETE imperative action — start with a verb. null if action_signal=skip.>",
  "valid": true | false
}

If the article is marketing fluff or unrelated: "valid": false.
ARRAY LENGTH = NUMBER OF ARTICLES. Order = input order.
"""

    user_prompt = base_prompt + "\n\nARTICLES:\n"
    for idx, content in enumerate(contents, 1):
        user_prompt += f"\n--- Article {idx} ---\n{content[:MAX_CONTENT_LENGTH]}\n"

    user_prompt += "\n\nReturn ONLY the JSON array. No comments, no code blocks."

    results = [None] * len(contents)

    try:
        response = together_client.chat.completions.create(
            model=model,
            messages=[{"role": "user", "content": user_prompt}],
            max_tokens=20000,  # 2000 tok/article × 10 batch = full safety margin for verbose articles. Together AI charges per actual token, not max budget.
            temperature=0.3,
            top_p=0.95,
        )
        from llm_client import strip_reasoning
        from llm_error_logger import log_llm_error
        response_text = strip_reasoning(response.choices[0].message.content).strip()
        usage = getattr(response, 'usage', None)
        finish = response.choices[0].finish_reason if response.choices else None
        tok_in = getattr(usage, 'prompt_tokens', None) if usage else None
        tok_out = getattr(usage, 'completion_tokens', None) if usage else None

        # Strip markdown fences
        if response_text.startswith("```"):
            response_text = re.sub(r"^```(?:json)?\s*", "", response_text)
            response_text = re.sub(r"\s*```\s*$", "", response_text)

        # Parse JSON array
        import json as _json
        # Find first [...] block. Use greedy + DOTALL so multi-line arrays parse.
        # gpt-oss-20b sometimes emits trailing junk (e.g. "]}") after the array;
        # we try to repair if standard parsing fails.
        arr_match = re.search(r"\[.*\]", response_text, re.DOTALL)
        if not arr_match:
            log_llm_error(
                kind="parse_failure",
                model=model,
                raw_response=response_text,
                parse_error="No JSON array found in LLM response",
                prompt_tokens=tok_in, completion_tokens=tok_out, finish_reason=finish,
                context={"batch_size": len(contents), "stage": "process_with_gpt"},
            )
            print(f"WARNING: process_with_gpt got no JSON array — bailing (logged to llm_errors.jsonl)")
            return results

        json_text = arr_match.group(0)
        try:
            parsed = _json.loads(json_text)
        except _json.JSONDecodeError as e:
            # Try repair (handles known gpt-oss-20b bugs: ]} suffix, trailing commas, etc.)
            repaired = _try_repair_json_array(json_text)
            if repaired:
                try:
                    parsed = _json.loads(repaired)
                    print(f"  ✓ JSON repaired (was: {e.msg})")
                    e = None  # mark as recovered
                except _json.JSONDecodeError as e2:
                    e = e2
            if e is not None:
                log_llm_error(
                    kind="parse_failure",
                    model=model,
                    raw_response=response_text,
                    parse_error=f"JSONDecodeError (repair failed): {e}",
                    exception=e,
                    prompt_tokens=tok_in, completion_tokens=tok_out, finish_reason=finish,
                    context={"batch_size": len(contents), "stage": "process_with_gpt"},
                )
                print(f"WARNING: process_with_gpt JSON-parse failed (repair failed): {e} (logged)")
                return results

        if not isinstance(parsed, list):
            log_llm_error(
                kind="validation_failure",
                model=model,
                raw_response=response_text,
                parse_error=f"Expected list, got {type(parsed).__name__}",
                prompt_tokens=tok_in, completion_tokens=tok_out, finish_reason=finish,
                context={"batch_size": len(contents), "stage": "process_with_gpt"},
            )
            print(f"WARNING: process_with_gpt expected list, got {type(parsed)}")
            return results

        if len(parsed) != len(contents):
            log_llm_error(
                kind="validation_failure",
                model=model,
                raw_response=response_text,
                parse_error=f"Slot count mismatch: got {len(parsed)} items for {len(contents)} inputs",
                prompt_tokens=tok_in, completion_tokens=tok_out, finish_reason=finish,
                context={"batch_size": len(contents), "stage": "process_with_gpt"},
            )
            print(f"WARNING: process_with_gpt got {len(parsed)} items for "
                  f"{len(contents)} inputs — slot mapping uncertain, returning None")
            return results

        for idx, item in enumerate(parsed):
            try:
                if not isinstance(item, dict):
                    continue
                # Save articles EVEN when the LLM flagged valid:false — that gives us
                # action_signal=skip in the UI instead of hiding them entirely.
                # Previous logic: skipped everything with valid:false → empty feed.

                title = (item.get("title") or "").strip()
                summary = (item.get("summary") or "").strip()
                tags_list = item.get("tags") or []

                if not title or len(title) < 10:
                    print(f"Slot {idx}: invalid title: {title!r}")
                    continue
                # All articles need a real summary now (no lite-tier shortcut).
                if not summary:
                    summary = title  # Fall back to title as last resort
                if len(summary) < 30:
                    print(f"Slot {idx}: invalid summary: {summary[:80]!r}")
                    continue

                tags_str = ", ".join(t.strip() for t in tags_list[:5] if t)
                grouping_tags = ",".join(t.lower().replace(" ", "") for t in tags_list[:5] if t)

                # TechCategory as "main_category" — reuse the MainCategory table
                tech_cat = (item.get("tech_category") or "other").strip().lower()
                main_category = get_or_create_main_category(session, tech_cat)

                # Validate enum values defensively
                action_signal = (item.get("action_signal") or "good-to-know").strip().lower()
                if action_signal not in {"urgent", "claude-update", "next-sprint", "good-to-know", "skip"}:
                    action_signal = "good-to-know"

                relevance = item.get("relevance_score")
                try:
                    relevance = max(0, min(10, int(relevance))) if relevance is not None else 5
                except (ValueError, TypeError):
                    relevance = 5

                # Extra extraction (stack_tags + deadline)
                try:
                    import intel as wi
                    # Pass in the original text so CVE-IDs are captured even when
                    # the LLM translation strips them from the English summary.
                    orig_text = contents[idx] if idx < len(contents) else ""
                    stack_tags = wi.extract_stack_tags(
                        title, summary, item.get("tldr_for_dev") or "",
                        original_text=orig_text
                    )
                    vgn_text = item.get("what_to_do_now") or ""
                    deadline = wi.extract_deadline(vgn_text + " " + (item.get("tldr_for_dev") or ""))
                except Exception:
                    stack_tags = []
                    deadline = None

                results[idx] = {
                    "title": title[:MAX_TITLE_LENGTH],
                    "summary": summary[:MAX_SUMMARY_LENGTH],
                    "display_tags": tags_str[:MAX_TITLE_LENGTH],
                    "grouping_tags": grouping_tags[:MAX_TITLE_LENGTH],
                    "main_category_id": str(main_category.id),
                    # Allsikt-specific fields
                    "action_signal": action_signal,
                    "relevance_score": relevance,
                    "customer_impact": item.get("customer_impact") or [],
                    "tldr_for_dev": (item.get("tldr_for_dev") or "")[:320] or None,
                    "tech_category": tech_cat[:40],
                    "key_changes": item.get("key_changes") or [],
                    "what_to_do_now": (item.get("what_to_do_now") or None),
                    "stack_tags": stack_tags,
                    "action_deadline": deadline,
                }
            except Exception as e:
                from llm_error_logger import log_llm_error
                log_llm_error(
                    kind="validation_failure",
                    model=model,
                    raw_response=str(item)[:2000],
                    parse_error=f"Slot {idx} processing error: {e}",
                    exception=e,
                    context={"slot": idx, "batch_size": len(contents), "stage": "process_with_gpt:item_validation"},
                )
                print(f"Slot {idx}: error processing item: {e} (logged)")
                continue

        return results

    except Exception as e:
        backend = os.getenv("LLM_BACKEND", "together")
        from llm_error_logger import log_llm_error
        log_llm_error(
            kind="api_error",
            model=model,
            raw_response=None,
            exception=e,
            parse_error=f"LLM API call failed (backend={backend}): {type(e).__name__}",
            context={"batch_size": len(contents), "backend": backend, "stage": "process_with_gpt:api_call"},
        )
        print(f"Error calling LLM ({backend}): {type(e).__name__}: {e} (logged)")
        return results

def parse_date(date_str):
    """Parse date string in any format to timezone-aware datetime"""
    if not date_str:
        return None

    try:
        # Try ISO format first
        dt = datetime.fromisoformat(date_str.replace('Z', '+00:00'))
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=pytz.UTC)
        return dt
    except ValueError:
        try:
            # Try email format
            dt = parsedate_to_datetime(date_str)
            if dt.tzinfo is None:
                dt = dt.replace(tzinfo=pytz.UTC)
            return dt
        except:
            print(f"Failed to parse date: {date_str}")
            return None

# Minimum chars of actual article body required before sending to the LLM.
# Below this we'd just be feeding metadata (HN/Reddit link-shares are typically
# 100-200 chars of "Article URL: ... Comments URL: ... Points: N") and the LLM
# would hallucinate the article from its training data. 300 chars ≈ 2-3 short
# paragraphs of real content.
MIN_CONTENT_CHARS = 300

# Function to catch trash articles as early as possible in the process.
def is_valid_content(content, min_chars=10):
    """Check if content meets minimum quality standards.

    Args:
        content: text to validate (string)
        min_chars: minimum length floor. Default 10 — for short fields like
                   titles. Pass MIN_CONTENT_CHARS (300) when validating article
                   body to reject HN/Reddit metadata-only entries.

    Rejects:
    - Empty / null content
    - Content shorter than min_chars
    - Pure-metadata patterns ("Article URL: ... Comments URL: ...")  — only
      checked when min_chars indicates body validation (>= 100)
    - Known placeholder strings from LLM output
    """
    placeholder_texts = [
        "No title available",
        "No article text available",
        "No summary available",
        "No information",
        "INVALID ARTICLE.",
        "INVALID ARTICLE",
        "LLM marked article as invalid, skipping",
    ]

    if not content:
        return False

    text = str(content).strip()

    # 1. Length check — reject if below floor
    if len(text) < min_chars:
        return False

    # The metadata-pattern checks below only make sense for body validation
    # (where min_chars is high). Skip for title/short-field validation.
    if min_chars >= 100:
        lower = text.lower()
        # 2. Reject HN-only metadata (matches "Article URL: ... Comments URL: ...")
        if 'article url:' in lower and 'comments url:' in lower and len(text) < 500:
            return False
        # 3. Reject pure Reddit link-shares — title + comments link, no body
        if lower.count('reddit.com') >= 2 and len(text) < 400:
            return False

    # 4. Placeholder check (always run)
    lower = text.lower()
    for placeholder in placeholder_texts:
        if placeholder.lower() in lower:
            return False

    return True

def _split_batch_via_pre_cluster(current_batch, batch_metadata, source, session):
    """Pre-LLM cluster filter — split the batch into (matched, remaining).

    For each article in the batch, check SBERT similarity against the last 24h
    of approved + classified articles. If match >= threshold, create an inherited
    Article directly without an LLM call.

    Returns (inherited_articles, remaining_batch, remaining_metadata).

    When PRE_LLM_CLUSTER_ENABLED=false: returns the unchanged batch.
    """
    if not PRE_LLM_CLUSTER_ENABLED or not current_batch:
        return [], current_batch, batch_metadata

    inherited_articles = []
    remaining_batch = []
    remaining_metadata = []

    for content, meta in zip(current_batch, batch_metadata):
        try:
            match = find_anchor_match(
                title=meta.get("rss_title") or "",
                content=content or "",
                session=session,
            )
        except Exception as e:
            print(f"  Pre-cluster check failed (fallback to LLM): {e}")
            match = None

        if match is None:
            remaining_batch.append(content)
            remaining_metadata.append(meta)
            continue

        anchor, sim, embedding = match
        try:
            article = make_inherited_article(
                rss_title=meta.get("rss_title") or "",
                link=meta["link"],
                source=source,
                image_url=meta.get("image_url"),
                author=meta.get("author"),
                original_text=meta.get("original_text"),
                embedding=embedding,
                anchor=anchor,
            )
            inherited_articles.append(article)
            print(
                f"  Pre-LLM cluster MATCH (sim={sim:.3f}): "
                f"'{(meta.get('rss_title') or '')[:60]}' → inherits from {anchor.id[:8]} "
                f"({anchor.action_signal}/{anchor.tech_category})"
            )
        except Exception as e:
            print(f"  Failed to build inherited article (fallback to LLM): {e}")
            remaining_batch.append(content)
            remaining_metadata.append(meta)

    if inherited_articles:
        print(
            f"  Pre-LLM cluster: {len(inherited_articles)} matched (skip LLM), "
            f"{len(remaining_batch)} sent to LLM"
        )

    return inherited_articles, remaining_batch, remaining_metadata


def _queue_inherited_articles(inherited_articles, session):
    """Queue articles with inherited classification. Returns number that succeeded."""
    queued = 0
    for art in inherited_articles:
        try:
            if queue_article(art, session, None, None):
                queued += 1
            else:
                print(f"  Failed to queue inherited article: {art.title}")
        except Exception as e:
            print(f"  Error queuing inherited article: {e}")
    return queued


def fetch_feed_articles(source, url, api_key):
    """Fetch articles from feed with RAG integration and content validation"""
    # Create OpenAI client with provided API key
    together_client = _make_llm(api_key)

    # Get queue number from the API key index for logging.
    # Guard against ValueError when LLM_BACKEND=claude_sdk or if api_key isn't
    # in the Together config (then a mock key is used).
    try:
        queue_num = list(config.TOGETHER_API_KEYS.keys())[list(config.TOGETHER_API_KEYS.values()).index(api_key)]
    except (ValueError, AttributeError):
        queue_num = "claude" if os.getenv("LLM_BACKEND") == "claude_sdk" else "?"
    print(f"\nQueue {queue_num} starting to fetch from feed: {source}")
    start_time = time.time()

    # Use the shared module-level engine — previously a new engine + pool
    # was created per fetch (138 feeds × 4 workers = ~550 engine instances/run →
    # connection-pool exhaustion risk).
    SessionLocal = _get_session_factory()
    session = SessionLocal()

    processed_articles = []  # Track processed articles

    # Initialize RAG engine if available
    try:
        from core.rag_engine import RAGEngine
        rag_engine = RAGEngine()
        rag_available = True
        print(f"RAG engine initialized for feed processing")
    except Exception as e:
        print(f"RAG engine not available: {e}")
        rag_available = False
        rag_engine = None

    try:
        # Use the new RSS endpoint fetching method instead of archive
        feed_data = fetch_from_rss_endpoint(source, url)
        if not feed_data:
            print(f"Queue {queue_num}: No feed data found for {source}")
            return processed_articles

        articles_processed = 0
        articles_skipped = 0
        batch_size = 10  # Process 10 articles at a time

        # First, collect all URLs and check them in batch
        urls_to_check = []
        url_to_entry_map = {}

        for entry in feed_data['entries'][:MAX_ARTICLES_PER_FEED]:
            if 'link' not in entry or not entry['link']:
                continue

            # Clean and truncate the link.
            # Uses the same normalization as event_injector._normalize_link
            # to prevent dedup mismatch (/article vs /article/).
            cleaned_link = entry['link'].split('?')[0].split('#')[0].rstrip('/')[:MAX_URL_LENGTH]
            urls_to_check.append(cleaned_link)
            url_to_entry_map[cleaned_link] = entry

        # Randomize order of URLs
        url_list = list(url_to_entry_map.items())
        random.shuffle(url_list)
        url_to_entry_map = dict(url_list)

        # Batch check all URLs against database
        existing_urls = session.query(Article.link).filter(
            Article.link.in_(urls_to_check)
        ).all()
        existing_urls = set(url[0] for url in existing_urls)

        # Collect articles in batches
        current_batch = []
        batch_metadata = []

        for cleaned_link, entry in url_to_entry_map.items():
            try:
                # Skip if article already exists
                if cleaned_link in existing_urls:
                    articles_skipped += 1
                    print(f"Worker {queue_num}: Article exists, skipping: {cleaned_link}")
                    continue

                # Get RSS title
                rss_title = entry.get('title', '').strip()[:MAX_TITLE_LENGTH]
                if not rss_title:
                    print(f"Worker {queue_num}: Skipping article with no title: {cleaned_link}")
                    continue

                print(f"Worker {queue_num}: Processing new article: {rss_title[:50]}...")

                # Get content directly from entry
                content = entry.get('content')
                if not content:
                    print(f"Worker {queue_num}: No content found in RSS for {cleaned_link}")
                    continue
                
                # Validate article BODY before processing — use higher threshold
                # to reject HN/Reddit metadata-only entries.
                # IMPORTANT: validate against original_text (HTML-stripped), not
                # raw `content` (HTML markup inflates length and lets thin Reddit
                # entries past the floor).
                body_for_validation = entry.get('original_text') or content
                if not is_valid_content(body_for_validation, min_chars=MIN_CONTENT_CHARS):
                    print(f"Worker {queue_num}: Content validation failed for {cleaned_link} ({len(body_for_validation or '')} chars)")
                    articles_skipped += 1
                    continue

                # Extract image URL — try in order:
                # 1. media:content (RSS Media RSS)
                # 2. media:thumbnail
                # 3. enclosure (med image-mime)
                # 4. <img src> i content
                image_url = ""
                if entry.get('media_content'):
                    for media in entry.get('media_content'):
                        if isinstance(media, dict) and 'url' in media:
                            url = media['url']
                            if url and any(url.lower().endswith(e) for e in ('.jpg', '.jpeg', '.png', '.webp', '.gif')) or 'image' in str(media.get('type', '')).lower():
                                image_url = url
                                break
                            elif url and not image_url:
                                image_url = url
                if not image_url and entry.get('links'):
                    for link in entry.get('links') or []:
                        if isinstance(link, dict) and 'image' in str(link.get('type', '')).lower():
                            image_url = link.get('href', '')
                            if image_url:
                                break
                if not image_url and content:
                    # Last resort: regex in content for <img src>
                    img_match = re.search(r'<img[^>]+src=["\']([^"\']+)["\']', content)
                    if img_match:
                        candidate = img_match.group(1)
                        if any(candidate.lower().endswith(e) for e in ('.jpg', '.jpeg', '.png', '.webp', '.gif')):
                            image_url = candidate

                # Add to current batch
                current_batch.append(content)
                # Extract author + original_text from entry for allsikt fields
                _author = entry.get('author') or entry.get('dc_creator')
                if _author and isinstance(_author, str):
                    _author = _author.strip()[:255]
                else:
                    _author = None
                _otext = None
                if content:
                    try:
                        _otext = re.sub(r'<[^>]+>', ' ', content)
                        _otext = re.sub(r'\s+', ' ', _otext).strip()[:20000]
                    except Exception:
                        pass
                batch_metadata.append({
                    'rss_title': rss_title,
                    'link': cleaned_link,
                    'image_url': image_url[:MAX_URL_LENGTH] if image_url else None,
                    'entry': entry,
                    'author': _author,
                    'original_text': _otext,
                })

                # Process batch when it reaches size
                if len(current_batch) >= batch_size:
                    try:
                        # PRE-LLM CLUSTER: inherit classification from existing stories,
                        # skip LLM call on duplicates
                        inherited_articles, current_batch, batch_metadata = (
                            _split_batch_via_pre_cluster(
                                current_batch, batch_metadata, source, session
                            )
                        )
                        if inherited_articles:
                            n_queued = _queue_inherited_articles(inherited_articles, session)
                            articles_processed += n_queued

                        if not current_batch:
                            # Everything matched — nothing left for the LLM
                            current_batch = []
                            batch_metadata = []
                            time.sleep(2)
                            continue

                        print(f"Worker {queue_num}: Processing batch of {len(current_batch)} articles with {SINGLE_ARTICLE_MODEL}")
                        processed_contents = process_with_gpt(current_batch, together_client, session)

                        # Queue each processed article
                        for proc_content, meta in zip(processed_contents, batch_metadata):
                            try:
                                # process_with_gpt returns None for slots where the LLM
                                # didn't yield valid content — skip, DON'T TOUCH meta.
                                if proc_content is None:
                                    articles_skipped += 1
                                    continue

                                # Validate processed content before queueing
                                if not is_valid_content(proc_content.get('title', '')):
                                    print(f"Worker {queue_num}: Skipping article with invalid processed title")
                                    articles_skipped += 1
                                    continue

                                if not is_valid_content(proc_content.get('summary', '')):
                                    print(f"Worker {queue_num}: Skipping article with invalid processed summary")
                                    articles_skipped += 1
                                    continue
                                
                                # Check for empty/placeholder tags
                                _dt = (proc_content.get('display_tags') or '').strip().lower()
                                if not _dt or _dt in ('other', 'other, other, other'):
                                    print(f"Worker {queue_num}: Skipping article with placeholder tags")
                                    articles_skipped += 1
                                    continue
                                
                                # Initialize grouped_original_titles
                                grouped_titles = {
                                    source: [{
                                        "title": meta['rss_title'],
                                        "url": meta['link'],
                                        "added_at": datetime.now(pytz.UTC).isoformat()
                                    }]
                                }

                                # Resolve source name → source_id via Source-table lookup.
                                from sources_seed import get_source_id_by_name
                                source_id = get_source_id_by_name(session, source)
                                if not source_id:
                                    print(f"  WARN: Source '{source}' not in DB — article saved without source_id")

                                # Create article object
                                article = Article(
                                    title=proc_content['title'],
                                    grouped_original_titles=grouped_titles,
                                    link=meta['link'],
                                    summary=proc_content['summary'],
                                    source_id=source_id,
                                    display_tags=proc_content['display_tags'],
                                    grouping_tags=proc_content['grouping_tags'],
                                    image_url=meta['image_url'],
                                    fetched_at=datetime.now(pytz.UTC),
                                    status='pending',
                                    ai_status='not_scored',
                                    sources_tags=f"{source}: {meta['link']}",
                                    main_category_id=proc_content['main_category_id'],
                                    action_signal=proc_content.get('action_signal'),
                                    relevance_score=proc_content.get('relevance_score'),
                                    customer_impact=proc_content.get('customer_impact'),
                                    tldr_for_dev=proc_content.get('tldr_for_dev'),
                                    tech_category=_override_category_by_source(source, proc_content.get('tech_category')),
                                    key_changes=proc_content.get('key_changes'),
                                    what_to_do_now=proc_content.get('what_to_do_now'),
                                    stack_tags=proc_content.get('stack_tags'),
                                    action_deadline=proc_content.get('action_deadline'),
                                    author=meta.get('author'),
                                    original_text=meta.get('original_text'),
                                )
                                
                                # Generate embedding if RAG is available
                                if rag_available:
                                    try:
                                        embedding = rag_engine.get_embedding(article)
                                        if embedding:
                                            article.embedding_vector = embedding
                                            print(f"Generated embedding for article")
                                    except Exception as e:
                                        print(f"Error generating embedding: {e}")

                                # Queue the article to the processing worker
                                if queue_article(article, session, None, None):
                                    articles_processed += 1
                                    processed_articles.append(article)
                                    print(f"Successfully queued article: {article.title}")
                                else:
                                    print(f"Failed to queue article: {article.title}")

                            except Exception as e:
                                print(f"Error queueing individual article: {e}")
                                continue

                    except Exception as e:
                        # Log URLs that were dropped so we can retry manually
                        lost_urls = [m.get('link', '?') for m in batch_metadata]
                        print(f"Error processing batch: {type(e).__name__}: {e}")
                        print(f"  Lost {len(lost_urls)} articles from batch (no retry):")
                        for u in lost_urls[:10]:
                            print(f"    - {u}")
                    finally:
                        current_batch = []
                        batch_metadata = []
                        time.sleep(2)  # Small delay between batches

            except Exception as e:
                print(f"Worker {queue_num} error processing article: {str(e)}")
                continue

        # Process any remaining articles in the final batch
        if current_batch:
            try:
                # PRE-LLM CLUSTER on the final batch too
                inherited_articles, current_batch, batch_metadata = (
                    _split_batch_via_pre_cluster(
                        current_batch, batch_metadata, source, session
                    )
                )
                if inherited_articles:
                    n_queued = _queue_inherited_articles(inherited_articles, session)
                    articles_processed += n_queued

                if not current_batch:
                    # Everything matched — nothing left for the LLM
                    processed_contents = []
                else:
                    print(f"Worker {queue_num}: Processing final batch of {len(current_batch)} articles with {SINGLE_ARTICLE_MODEL}")
                    processed_contents = process_with_gpt(current_batch, together_client, session)

                # Queue each processed article
                for proc_content, meta in zip(processed_contents, batch_metadata):
                    try:
                        # process_with_gpt returns None for slots where the LLM
                        # didn't yield valid content — skip, DON'T TOUCH meta.
                        if proc_content is None:
                            articles_skipped += 1
                            continue

                        # Validate processed content before queueing
                        if not is_valid_content(proc_content.get('title', '')):
                            print(f"Worker {queue_num}: Skipping article with invalid processed title")
                            articles_skipped += 1
                            continue

                        if not is_valid_content(proc_content.get('summary', '')):
                            print(f"Worker {queue_num}: Skipping article with invalid processed summary")
                            articles_skipped += 1
                            continue
                        
                        # Check for empty/placeholder tags
                        _dt2 = (proc_content.get('display_tags') or '').strip().lower()
                        if not _dt2 or _dt2 in ('other', 'other, other, other'):
                            print(f"Worker {queue_num}: Skipping article with placeholder tags")
                            articles_skipped += 1
                            continue

                        grouped_titles = {
                            source: [{
                                "title": meta['rss_title'],
                                "url": meta['link'],
                                "added_at": datetime.now(pytz.UTC).isoformat()
                            }]
                        }

                        from sources_seed import get_source_id_by_name
                        source_id = get_source_id_by_name(session, source)
                        if not source_id:
                            print(f"  WARN: Source '{source}' not in DB — article saved without source_id")

                        article = Article(
                            title=proc_content['title'],
                            grouped_original_titles=grouped_titles,
                            link=meta['link'],
                            summary=proc_content['summary'],
                            source_id=source_id,
                            display_tags=proc_content['display_tags'],
                            grouping_tags=proc_content['grouping_tags'],
                            image_url=meta['image_url'],
                            fetched_at=datetime.now(pytz.UTC),
                            status='pending',
                            ai_status='not_scored',
                            sources_tags=f"{source}: {meta['link']}",
                            main_category_id=proc_content['main_category_id'],
                            action_signal=proc_content.get('action_signal'),
                            relevance_score=proc_content.get('relevance_score'),
                            customer_impact=proc_content.get('customer_impact'),
                            tldr_for_dev=proc_content.get('tldr_for_dev'),
                            tech_category=_override_category_by_source(source, proc_content.get('tech_category')),
                            key_changes=proc_content.get('key_changes'),
                            what_to_do_now=proc_content.get('what_to_do_now'),
                            stack_tags=proc_content.get('stack_tags'),
                            action_deadline=proc_content.get('action_deadline'),
                            author=meta.get('author'),
                            original_text=meta.get('original_text'),
                        )
                        
                        # Generate embedding if RAG is available
                        if rag_available:
                            try:
                                embedding = rag_engine.get_embedding(article)
                                if embedding:
                                    article.embedding_vector = embedding
                                    print(f"Generated embedding for article")
                            except Exception as e:
                                print(f"Error generating embedding: {e}")

                        if queue_article(article, session, None, None):
                            articles_processed += 1
                            processed_articles.append(article)
                            print(f"Successfully queued article: {article.title}")
                        else:
                            print(f"Failed to queue article: {article.title}")

                    except Exception as e:
                        print(f"Error queueing individual article: {e}")
                        continue

            except Exception as e:
                lost_urls = [m.get('link', '?') for m in batch_metadata]
                print(f"Error processing final batch: {type(e).__name__}: {e}")
                print(f"  Lost {len(lost_urls)} articles from final batch (no retry):")
                for u in lost_urls[:10]:
                    print(f"    - {u}")

        # CRITICAL: commit any MainCategory rows we created via get_or_create_main_category
        # before returning. Without this, session.close() in finally rolls them back, and
        # process_workers later fail with ForeignKeyViolation on articles_main_category_id_fkey
        # because the queued article references a category that never landed in the DB.
        try:
            session.commit()
        except Exception as e:
            print(f"Error committing fetch_feed_articles session: {e}")
            session.rollback()

        end_time = time.time()
        total_time = end_time - start_time
        print(f"\nWorker {queue_num} Summary:")
        print(f"Source: {source}")
        print(f"New articles processed and queued: {articles_processed}")
        print(f"Existing articles skipped: {articles_skipped}")
        print(f"Total time: {total_time:.2f} seconds")
        if articles_processed > 0:
            print(f"Average time per new article: {total_time/articles_processed:.2f} seconds")

        return processed_articles  # Return list of processed articles

    except Exception as e:
        print(f"Worker {queue_num} encountered error with source {source}: {str(e)}")
        try:
            session.commit()  # commit any partial MainCategory creates so queued articles aren't orphaned
        except Exception:
            session.rollback()
        return processed_articles  # Return any articles processed before error
    finally:
        session.close()

def fetch_news(check_interval=300):  # 5 minute default interval
    """Continuous news fetching without waiting for phases"""
    print("Starting continuous news fetch cycle...")
    engine = create_engine(config.SQLALCHEMY_DATABASE_URI)
    SessionLocal = sessionmaker(bind=engine)
    session = SessionLocal()
    redis_conn = Redis(host=os.getenv('REDIS_HOST', 'localhost'), port=int(os.getenv('REDIS_PORT', '6379')))

    try:
        # Track active jobs and statistics
        active_jobs = {1: [], 2: [], 3: [], 4: []}
        stats = {
            'articles_processed': 0,
            'fetch_completed': {1: 0, 2: 0, 3: 0, 4: 0},
            'fetch_failed': {1: 0, 2: 0, 3: 0, 4: 0},
            'processing_completed': 0,
            'processing_failed': 0,
            'cycle_start_time': datetime.now(pytz.UTC)
        }

        # Map worker queues to their sources
        worker_sources = {
            1: queue_1_items,
            2: queue_2_items,
            3: queue_3_items,
            4: queue_4_items
        }

        while True:
            cycle_start = datetime.now(pytz.UTC)
            print(f"\nStarting new fetch cycle at {cycle_start}")

            # Cleanup stale jobs (older than 1 hour)
            stale_cutoff = datetime.now(pytz.UTC) - timedelta(hours=1)
            for worker_num in range(1, 5):
                active_jobs[worker_num] = [
                    job for job in active_jobs[worker_num]
                    if job.enqueued_at and job.enqueued_at > stale_cutoff
                ]

                # Check if jobs are finished
                completed_jobs = []
                for job in active_jobs[worker_num]:
                    try:
                        if job.is_finished:
                            completed_jobs.append(job)
                            stats['fetch_completed'][worker_num] += 1
                            print(f"Worker {worker_num} completed fetch for source")
                        elif job.is_failed:
                            completed_jobs.append(job)
                            stats['fetch_failed'][worker_num] += 1
                            print(f"Worker {worker_num} failed job: {job.exc_info}")
                    except Exception as e:
                        print(f"Error checking job status: {e}")
                        completed_jobs.append(job)
                        stats['fetch_failed'][worker_num] += 1

                # Remove completed jobs
                for job in completed_jobs:
                    active_jobs[worker_num].remove(job)

                # Check worker queue size before adding new jobs
                worker_queue = Queue(f'news_queue_{worker_num}', connection=redis_conn)
                fetch_queue = Queue(f'fetch_queue_{worker_num}', connection=redis_conn)

                # Queue new jobs if worker isn't too busy. Backpressure on BOTH queues:
                # - news_queue (worker_queue): processed articles waiting for the LLM
                # - fetch_queue: RSS fetches waiting for fetch_workers
                # Previously only news_queue was checked → fetch_queue grew unbounded.
                if (len(active_jobs[worker_num]) < 5
                        and worker_queue.count < MAX_QUEUE_SIZE
                        and fetch_queue.count < MAX_QUEUE_SIZE):
                    sources = worker_sources[worker_num]
                    for source, url in sources.items():
                        try:
                            # Check if we already have an active job for this source
                            if not any(job.args[0] == source for job in active_jobs[worker_num]):
                                job = queue_feed_fetch(source, url)
                                if job:  # job might be None if queue is full
                                    active_jobs[worker_num].append(job)
                                    print(f"Queued {source} to worker {worker_num}. "
                                          f"Active jobs: {len(active_jobs[worker_num])}")
                        except Exception as e:
                            print(f"Error queueing fetch for {source} to worker {worker_num}: {e}")
                            continue

            # Log comprehensive status
            total_active_jobs = sum(len(jobs) for jobs in active_jobs.values())
            print(f"\nStatus update at {datetime.now(pytz.UTC)}:")
            print(f"Running since: {stats['cycle_start_time']}")
            print(f"Total articles processed: {stats['articles_processed']}/{MAX_TOTAL_ARTICLES}")
            print(f"Fetch statistics:")
            for worker_num in range(1, 5):
                print(f"Worker {worker_num}:")
                print(f"  Active jobs: {len(active_jobs[worker_num])}")
                print(f"  Completed: {stats['fetch_completed'][worker_num]}")
                print(f"  Failed: {stats['fetch_failed'][worker_num]}")
                print(f"  Queue sizes - Fetch: {fetch_queue.count}, Processing: {worker_queue.count}")
            print(f"Processing statistics:")
            print(f"  Completed: {stats['processing_completed']}")
            print(f"  Failed: {stats['processing_failed']}")
            print(f"Total active jobs: {total_active_jobs}")

            # Commit any pending changes
            try:
                session.commit()
            except Exception as e:
                print(f"Error committing changes: {e}")
                session.rollback()

            # Calculate time to wait
            cycle_duration = (datetime.now(pytz.UTC) - cycle_start).total_seconds()
            wait_time = max(0, check_interval - cycle_duration)
            if wait_time > 0:
                print(f"Waiting {wait_time:.1f} seconds before next cycle")
                time.sleep(wait_time)

    except KeyboardInterrupt:
        print("\nShutdown requested.")
    except Exception as e:
        print(f"Error in continuous fetch: {e}")
        session.rollback()
    finally:
        session.close()
        redis_conn.close()

if __name__ == "__main__":
    together_client = _make_llm(config.TOGETHER_API_KEYS[1])
    fetch_news(together_client)