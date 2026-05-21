"""
article_merger.py — Post-grouping consolidation runner.

Workers (find_similar_article) do fast pairwise greedy grouping at fetch time.
That fragments clusters: one release can end up as 3-4 separate groups because
articles arrived in the wrong order or the source text differed.

This runs on a schedule (every few minutes) and re-merges related groups using
Union-Find over LLM-confirmed pairs.

INVARIANTS:
  1. Approved=anchor: an approved article's id, link, title, summary, group_id,
     slug NEVER change after merge — only grouped_original_titles, sources_tags,
     last_updated, version are updated. SEO/social shares stay intact.
  2. Pending=mutable: can be absorbed, regenerated, deleted.
  3. Original data is sacred: grouped_original_titles is always preserved append-only.

ANCHOR SELECTION (in order):
  1. Someone in the cluster is approved → they win. If multiple approved: oldest.
  2. No approved → highest ai_score. Tie-break: oldest fetched_at.

LLM ARBITER (gpt-oss-120b):
  - Called only in the uncertainty zone 0.50-0.78
  - < 0.50 → auto-skip
  - >= 0.78 → auto-merge
  - Takes rich context: titles, summaries, sources, times
  - Reasoning is saved in merge_log for audit
"""
from __future__ import annotations

import os
import json
import re
import time
import logging
from datetime import datetime, timedelta
from typing import List, Tuple, Dict, Optional

import numpy as np
import pytz
from sqlalchemy import or_
from sqlalchemy.exc import SQLAlchemyError

logger = logging.getLogger(__name__)

# Threshold configuration
MERGE_AUTO_THRESHOLD = float(os.getenv("MERGE_AUTO_THRESHOLD", "0.82"))
# Raised 2026-05-04: 0.50 was too lenient — LLM arbiter spent tokens on
# clearly-unrelated pairs. 0.60 keeps borderline cases (where hybrid score
# alone isn't decisive) but skips obvious mismatches.
MERGE_LLM_LOWER = float(os.getenv("MERGE_LLM_LOWER", "0.50"))
MERGE_TIME_WINDOW_HOURS = int(os.getenv("MERGE_TIME_WINDOW_HOURS", "96"))
MERGE_MAX_LLM_CALLS_PER_CYCLE = int(os.getenv("MERGE_MAX_LLM_CALLS_PER_CYCLE", "60"))
MERGE_MAX_CLUSTER_SIZE = int(os.getenv("MERGE_MAX_CLUSTER_SIZE", "15"))
ARBITER_MODEL = os.getenv("MERGE_ARBITER_MODEL", "openai/gpt-oss-120b")
RESUMMARIZE_THRESHOLD_PCT = float(os.getenv("MERGE_RESUMMARIZE_PCT", "0.5"))
RESUMMARIZE_THRESHOLD_ABS = int(os.getenv("MERGE_RESUMMARIZE_ABS", "2"))

# Deep analysis: call the LLM to populate article.analysis when sources >= threshold
DEEP_ANALYSIS_MIN_SOURCES = int(os.getenv("MERGE_DEEP_ANALYSIS_MIN_SOURCES", "3"))
DEEP_ANALYSIS_ENABLED = os.getenv("MERGE_DEEP_ANALYSIS_ENABLED", "1") == "1"

# Auto-approve config — high-quality article rows self-publish
AUTO_APPROVE_ENABLED = os.getenv("MERGE_AUTO_APPROVE", "1") == "1"
AUTO_APPROVE_MIN_SOURCES = int(os.getenv("MERGE_AUTO_APPROVE_MIN_SOURCES", "3"))
AUTO_APPROVE_MIN_SCORE = float(os.getenv("MERGE_AUTO_APPROVE_MIN_SCORE", "0.60"))
# When sources >= this threshold, ai_score >= 0.30 is enough for auto-approve.
# Rationale: an event reported by 5+ different sources is newsworthy regardless of scorer.
AUTO_APPROVE_HIGH_SOURCES = int(os.getenv("MERGE_AUTO_APPROVE_HIGH_SOURCES", "5"))
AUTO_APPROVE_HIGH_SOURCES_MIN_SCORE = float(os.getenv("MERGE_AUTO_APPROVE_HIGH_SOURCES_MIN_SCORE", "0.30"))


# ============================================================
# UnionFind helper
# ============================================================
class UnionFind:
    def __init__(self):
        self.parent: Dict[str, str] = {}

    def find(self, x: str) -> str:
        if x not in self.parent:
            self.parent[x] = x
            return x
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a: str, b: str) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.parent[ra] = rb

    def clusters(self) -> Dict[str, List[str]]:
        out: Dict[str, List[str]] = {}
        for x in list(self.parent.keys()):
            r = self.find(x)
            out.setdefault(r, []).append(x)
        return out


# ============================================================
# Similarity (same weights as find_similar_article)
# ============================================================
def hybrid_similarity(text_a: str, text_b: str, sbert_model, vectorizer=None) -> float:
    """0.7×SBERT + 0.3×TFIDF. With a single-pair corpus TFIDF gets locally unstable — but
    we use the same weights as live-grouping for consistency."""
    if not text_a or not text_b:
        return 0.0
    embeddings = sbert_model.encode([text_a, text_b], normalize_embeddings=True)
    sbert = float(np.dot(embeddings[0], embeddings[1]))

    if vectorizer is None:
        from sklearn.feature_extraction.text import TfidfVectorizer
        from sklearn.preprocessing import normalize as _norm
        try:
            mat = TfidfVectorizer(max_features=5000, ngram_range=(1, 2), min_df=1, max_df=0.95).fit_transform([text_a, text_b])
            mat = _norm(mat, norm="l2", axis=1)
            tfidf = float((mat[0] @ mat[1].T).toarray().flatten()[0])
        except Exception:
            tfidf = 0.0
    else:
        # Use existing vectorizer that was fitted over the whole corpus
        mat = vectorizer.transform([text_a, text_b])
        from sklearn.preprocessing import normalize as _norm
        mat = _norm(mat, norm="l2", axis=1)
        tfidf = float((mat[0] @ mat[1].T).toarray().flatten()[0])

    return 0.7 * sbert + 0.3 * tfidf


def article_text_for_compare(article) -> str:
    """Build compare-text from article + its original titles.

    We use the AI title + summary + all original headlines. The original headlines
    are critical — that's where the semantic signal from the source editors
    lives, NOT in the AI-generated group.
    """
    parts = [article.title or "", article.summary or ""]
    if article.grouped_original_titles:
        gt = article.grouped_original_titles
        if isinstance(gt, str):
            try:
                gt = json.loads(gt)
            except Exception:
                gt = {}
        if isinstance(gt, dict):
            for entries in gt.values():
                if not isinstance(entries, list):
                    continue
                for entry in entries:
                    if isinstance(entry, dict):
                        parts.append(entry.get("title", "") or "")
                        # Include only the beginning of summary for perf
                        parts.append((entry.get("summary", "") or "")[:200])
    return " ".join(p for p in parts if p)[:3000]


# ============================================================
# LLM arbiter
# ============================================================
def llm_arbiter_decision(article_a, article_b, llm_client) -> Tuple[Optional[bool], str]:
    """Return (decision, raw_response).

    decision: True = YES (merge), False = NO (skip), None = error
    """
    def fmt_sources(article):
        if not article.grouped_original_titles:
            return article.source or "unknown"
        gt = article.grouped_original_titles
        if isinstance(gt, str):
            try:
                gt = json.loads(gt)
            except Exception:
                return article.source or "unknown"
        return ", ".join(gt.keys()) if isinstance(gt, dict) else (article.source or "unknown")

    fetched_a = article_a.fetched_at.strftime("%Y-%m-%d %H:%M") if article_a.fetched_at else "unknown"
    fetched_b = article_b.fetched_at.strftime("%Y-%m-%d %H:%M") if article_b.fetched_at else "unknown"

    prompt = f"""You are a news editor. Decide whether two news articles are about the SAME underlying event — i.e. same location, same main actors, same sequence of events, or same immediate consequence.

WHAT COUNTS AS THE SAME EVENT:
- A match report and a side story about the same match -> same event (YES)
- Main article about an attack and follow-up on the perpetrator -> same event (YES)
- A politician's speech and a journalist's commentary on that same speech -> same event (YES)

WHAT DOES NOT COUNT:
- Two separate Trump statements on the same day -> different events (NO)
- Two different football matches involving the same team -> different events (NO)
- Two political parties both criticising the government -> different events (NO)

ARTICLE A
  Title: {article_a.title or '(missing)'}
  Sources: {fmt_sources(article_a)}
  Time: {fetched_a}
  Summary: {(article_a.summary or '')[:600]}

ARTICLE B
  Title: {article_b.title or '(missing)'}
  Sources: {fmt_sources(article_b)}
  Time: {fetched_b}
  Summary: {(article_b.summary or '')[:600]}

Think step by step:
1. What is the EVENT in A?
2. What is the EVENT in B?
3. Same location, same people, same sequence of events?
4. Could both articles sit together in a group of "different angles on the same thing"?

End your analysis with EXACTLY one of these lines:
ANSWER: YES
ANSWER: NO
"""

    try:
        response = llm_client.chat.completions.create(
            model=ARBITER_MODEL,
            messages=[{"role": "user", "content": prompt}],
            max_tokens=1000,
            temperature=0.0,
            timeout=30,  # 30s max — prevents hanging connections from accumulating threads
        )
        from llm_client import strip_reasoning
        raw = strip_reasoning(response.choices[0].message.content)
        # Find the last ANSWER: YES/NO (English) or SVAR: JA/NEJ (legacy)
        matches = re.findall(r'(?:ANSWER|SVAR):\s*(YES|NO|JA|NEJ)', raw.upper())
        if matches:
            last = matches[-1]
            return (last in ("YES", "JA")), raw
        # Fallback: look in the last 200 chars
        tail = raw[-200:].upper()
        has_yes = "YES" in tail or "JA" in tail
        has_no = "NO" in tail or "NEJ" in tail
        if has_yes and not has_no:
            return True, raw
        if has_no and not has_yes:
            return False, raw
        # Ambivalent — log it so we can analyze patterns
        from llm_error_logger import log_llm_error
        log_llm_error(
            kind="validation_failure",
            model=ARBITER_MODEL,
            raw_response=raw,
            parse_error="Arbiter response ambivalent: no clear YES/NO",
            context={
                "article_a_link": article_a.link,
                "article_b_link": article_b.link,
                "stage": "article_merger:arbiter",
            },
        )
        return None, raw
    except Exception as e:
        from llm_error_logger import log_llm_error
        log_llm_error(
            kind="api_error",
            model=ARBITER_MODEL,
            exception=e,
            parse_error=f"Arbiter API call failed: {type(e).__name__}",
            context={
                "article_a_link": getattr(article_a, 'link', None),
                "article_b_link": getattr(article_b, 'link', None),
                "stage": "article_merger:arbiter",
            },
        )
        logger.exception("LLM arbiter error")
        return None, f"ERROR: {e}"


# ============================================================
# Anchor selection
# ============================================================
def pick_anchor(articles: List) -> Tuple[object, List]:
    """Return (anchor, others_to_absorb).

    Rules (priority order):
      1. Approved → anchor (preserves SEO + social-share state). If multiple
         approved, oldest wins (most established).
      2. Otherwise, source authority dominates: an article from an official
         vendor source (OpenAI Blog, Anthropic Newsroom, WordPress.org, ...)
         beats third-party coverage of the same story. Authority = the
         curated 1-10 weight from sources_seed.py, with is_official bonus
         already baked in.
      3. Tie-break on authority: highest ai_score.
      4. Final tie-break: oldest fetched_at (= first to discover the story).
    """
    if not articles:
        raise ValueError("Empty cluster")
    approved = [a for a in articles if getattr(a, 'approved', False)]
    if approved:
        # Oldest approved wins — it has been longest in index/social-share circulation
        approved.sort(key=lambda a: a.fetched_at or datetime.min.replace(tzinfo=pytz.UTC))
        anchor = approved[0]
    else:
        def _authority(a):
            """Source-FK authority. None source_id → 0 (effectively last)."""
            so = getattr(a, 'source_obj', None)
            return getattr(so, 'authority', 0) if so else 0

        articles_sorted = sorted(
            articles,
            key=lambda a: (
                -_authority(a),                                              # highest authority first
                -(a.ai_score or 0.0),                                        # then ai_score
                a.fetched_at or datetime.max.replace(tzinfo=pytz.UTC),       # then oldest
            ),
        )
        anchor = articles_sorted[0]
    others = [a for a in articles if a.id != anchor.id]
    return anchor, others


# ============================================================
# Merge operation
# ============================================================
def merge_into_anchor(anchor, others: List, session, llm_client=None) -> Dict:
    """Merge other articles into the anchor.

    The anchor changes minimally (frozen if approved). Returns a dict with
    metadata about what changed, for audit logging.
    """
    from models import Article  # late import to avoid circular

    pre_source_count = 0
    pre_titles = anchor.grouped_original_titles or {}
    if isinstance(pre_titles, str):
        try:
            pre_titles = json.loads(pre_titles)
        except Exception:
            pre_titles = {}
    pre_source_count = len([s for s in pre_titles.keys() if s != 'youtube_videos'])

    # Track URLs that existed BEFORE merge to identify new sources after
    pre_urls: set = set()
    for src, entries in (pre_titles.items() if isinstance(pre_titles, dict) else []):
        if src == 'youtube_videos' or not isinstance(entries, list):
            continue
        for entry in entries:
            url = entry.get("url") if isinstance(entry, dict) else entry
            if url:
                pre_urls.add(url)

    # Build new grouped_original_titles + sources_tags from all articles
    merged_titles: Dict[str, list] = {}
    merged_url_set = set()
    # Track which articles were actually absorbed — only these are deleted later.
    # This guards against data loss if absorb_article skips a source (race-cond).
    absorbed_ids: set = set()

    def absorb_article(art) -> bool:
        """Return True if the article was absorbed (data added to merged_titles)."""
        if not art.grouped_original_titles:
            # Build from art.link + art.title.
            # Race-condition guard: paywall RSS (Breakit/DI Digital) often delivers
            # empty body. If Article.summary lacks content at merge time we'd save ""
            # permanently in grouped_original_titles → later LLM prompts ("what's new")
            # get 0 chars to work on and respond "give me content".
            # Fix: skip absorbing if summary < 50 chars — let the article wait
            # until AI summary generation has filled in, so absorption happens
            # in the next merge cycle with actual content.
            current_summary = (art.summary or "").strip()
            if len(current_summary) < 50:
                logger.debug(
                    f"absorb_article: skipping {art.source}/{art.id} due to empty summary "
                    f"({len(current_summary)} chars) — waiting for AI-summary generation"
                )
                return False
            if not art.link or art.link in merged_url_set:
                # Missing link or already absorbed — can't absorb
                return False
            merged_titles.setdefault(art.source or "unknown", []).append({
                "title": art.title or "",
                "url": art.link,
                "summary": current_summary,
                "added_at": (art.fetched_at or datetime.now(pytz.UTC)).isoformat(),
            })
            merged_url_set.add(art.link)
            absorbed_ids.add(art.id)
            return True
        gt = art.grouped_original_titles
        if isinstance(gt, str):
            try:
                gt = json.loads(gt)
            except Exception:
                gt = {}
        if not isinstance(gt, dict):
            return False
        any_absorbed = False
        for source, entries in gt.items():
            if not isinstance(entries, list):
                continue
            merged_titles.setdefault(source, [])
            for entry in entries:
                url = entry.get("url") if isinstance(entry, dict) else entry
                if url and url not in merged_url_set:
                    merged_url_set.add(url)
                    any_absorbed = True
                    if isinstance(entry, dict):
                        merged_titles[source].append(entry)
                    else:
                        merged_titles[source].append({
                            "title": "",
                            "url": entry,
                            "summary": "",
                            "added_at": datetime.now(pytz.UTC).isoformat(),
                        })
        if any_absorbed:
            absorbed_ids.add(art.id)
        return any_absorbed

    # Anchor first (preserve its existing order and data), then others
    absorb_article(anchor)
    for o in others:
        absorb_article(o)

    # Build sources_tags
    sources_tags = set()
    for source, entries in merged_titles.items():
        if source == 'youtube_videos':
            continue
        for entry in entries:
            url = entry.get("url") if isinstance(entry, dict) else entry
            if url:
                sources_tags.add(f"{source}: {url}")

    post_source_count = len([s for s in merged_titles.keys() if s != 'youtube_videos'])

    # Update anchor (FROZEN if approved: only titles/sources/last_updated/version)
    anchor.grouped_original_titles = merged_titles
    anchor.sources_tags = ','.join(sorted(sources_tags))
    anchor.last_updated = datetime.now(pytz.UTC)
    anchor.version = (anchor.version or 1) + 1
    anchor.has_unreviewed_updates = True

    # Source-criticism update — add criticism for new sources
    try:
        from utils import get_source_criticism
        existing_crit = {}
        if anchor.source_criticism:
            try:
                existing_crit = json.loads(anchor.source_criticism) if isinstance(anchor.source_criticism, str) else (anchor.source_criticism or {})
            except Exception:
                existing_crit = {}
        for source in merged_titles.keys():
            if source not in existing_crit and source != 'youtube_videos':
                crit = get_source_criticism(source)
                if crit and crit != "No criticism available.":
                    existing_crit[source] = crit
        anchor.source_criticism = json.dumps(existing_crit)
    except Exception as e:
        logger.warning(f"Source criticism update failed (non-critical): {e}")

    # Identify NEW entries (URLs that didn't exist before merge)
    new_entries: list = []
    for src, entries in merged_titles.items():
        if src == 'youtube_videos' or not isinstance(entries, list):
            continue
        for entry in entries:
            if not isinstance(entry, dict):
                continue
            url = entry.get("url")
            if url and url not in pre_urls:
                new_entries.append({**entry, "source": src})

    # Regenerate summary if source count increased significantly AND anchor isn't approved
    summary_regenerated = False
    if not getattr(anchor, 'approved', False) and llm_client is not None:
        delta_pct = (post_source_count - pre_source_count) / max(pre_source_count, 1)
        delta_abs = post_source_count - pre_source_count
        if delta_pct >= RESUMMARIZE_THRESHOLD_PCT or delta_abs >= RESUMMARIZE_THRESHOLD_ABS:
            try:
                summary_regenerated = _regenerate_summary(anchor, others, llm_client)
            except Exception as e:
                logger.warning(f"Summary regeneration failed (non-critical): {e}")

    # Increment summary: "what is new" since the last version.
    # Always runs when new sources have been added (even for approved anchors where summary is frozen).
    # This is the whole point — the user should see what the NEW sources add.
    increment_summary_generated = False
    if new_entries and llm_client is not None and not summary_regenerated:
        try:
            inc_text = _generate_increment_summary(anchor, new_entries, llm_client)
            if inc_text:
                _save_increment_to_update_data(anchor, inc_text, new_entries)
                increment_summary_generated = True
        except Exception as e:
            logger.warning(f"Increment summary failed (non-critical): {e}")

    # Generate deep analysis if criteria are met (independent of summary regen)
    if llm_client is not None:
        try:
            analysis = _generate_deep_analysis(anchor, llm_client)
            if analysis:
                anchor.analysis = analysis
        except Exception as e:
            logger.warning(f"Deep analysis failed (non-critical): {e}")

    # Delete ONLY articles that were actually absorbed.
    # Guard against data loss if absorb_article skipped a source (race-cond with
    # empty summary) — we previously deleted regardless, which made data disappear
    # without being in the anchor.
    deleted_ids: list = []
    skipped_ids: list = []
    for o in others:
        if o.id in absorbed_ids:
            deleted_ids.append(o.id)
            session.delete(o)
        else:
            skipped_ids.append(o.id)
            logger.warning(
                f"Skipping delete of {o.id} ({o.source}) — absorb_article returned "
                f"False (likely empty summary). Article waits for the next merge cycle."
            )

    return {
        "anchor_id": anchor.id,
        "anchor_was_approved": bool(getattr(anchor, 'approved', False)),
        "absorbed_ids": deleted_ids,
        "skipped_ids": skipped_ids,
        "pre_source_count": pre_source_count,
        "post_source_count": post_source_count,
        "summary_regenerated": summary_regenerated,
        "increment_generated": increment_summary_generated,
        "new_entries_count": len(new_entries),
    }


def _generate_deep_analysis(anchor, llm_client) -> Optional[str]:
    """Create a deep analysis (300-400 words) from all original sources in the group.

    Set on article.analysis so the "Detailed" button in the UI activates.
    Skips if: anchor.approved (frozen) or already has an analysis of reasonable length
    or too few sources.
    """
    if not DEEP_ANALYSIS_ENABLED or llm_client is None:
        return None
    # Approved anchor is frozen — never break the invariant by writing analysis.
    # (Previous bug: if an approved anchor lacked analysis it was written anyway, which
    # broke the approved=anchor rule.)
    if getattr(anchor, 'approved', False):
        return None
    if anchor.analysis and len(anchor.analysis) > 500:
        # Already a good analysis — skip
        return None

    # Collect original data
    gt = anchor.grouped_original_titles or {}
    if isinstance(gt, str):
        try:
            gt = json.loads(gt)
        except Exception:
            gt = {}
    if not isinstance(gt, dict):
        return None

    sources_count = len([s for s in gt.keys() if s != 'youtube_videos'])
    if sources_count < DEEP_ANALYSIS_MIN_SOURCES:
        return None

    # Build context — require actual body content (≥80 chars) per source.
    # Sources with only a title (paywalled RSS) confuse the LLM → "give me content".
    article_blocks = []
    for source, entries in gt.items():
        if source == 'youtube_videos' or not isinstance(entries, list):
            continue
        for entry in entries[:2]:
            if not isinstance(entry, dict):
                continue
            title = entry.get('title', '')[:200]
            summary = (entry.get('summary', '') or '').strip()[:500]
            if len(summary) >= 80:
                article_blocks.append(f"SOURCE: {source}\nTitle: {title}\nContent: {summary}")

    if len(article_blocks) < DEEP_ANALYSIS_MIN_SOURCES:
        return None

    from config import config as _cfg
    prompt = f"""You are analysing tech/dev news for {_cfg.ENGINE_PERSONA}.

Write an IN-DEPTH IMPACT ANALYSIS (300-400 words) based on the following {len(article_blocks)} sources covering the same event/release/topic.

The analysis must:
- Explain WHAT actually changed or shipped (short, fact-based)
- Compare how different sources frame it:
  * Vendor/first-party sources vs independent coverage — is there a sales angle?
  * Hype vs substance — is this real change or marketing?
  * Practical vs theoretical — which sources talk implementation, which talk concept?
- Assess IMPACT for the audience: who is affected and how?
- Concrete recommendation: what should they do now / next sprint / never?

SOURCES:

{chr(10).join(article_blocks)}

Write directly without a heading, no markdown, plain English text across 2-3 paragraphs. Be concrete and practical — avoid fluffy phrasing like "may potentially", "could possibly", "perhaps". State what applies."""

    try:
        from utils import chat_gpt
        analysis = chat_gpt(
            prompt,
            client=llm_client,
            model=os.getenv("LLM_MODEL", "openai/gpt-oss-120b"),
            temperature=0.4,
            max_tokens=2000,
        )
        if analysis and len(analysis) > 100 and "Could not generate" not in analysis:
            # Strip any markdown bold
            analysis = re.sub(r'\*{1,3}', '', analysis).strip()
            return analysis[:8000]  # cap to not blow up the DB field
    except Exception as e:
        logger.warning(f"Deep analysis generation failed: {e}")
    return None


def _generate_increment_summary(anchor, new_entries: list, llm_client) -> Optional[str]:
    """Generate "what's new" text based on the new sources' summaries.

    Runs at merge when new sources have been added. Returns 2-3 sentences of English text
    describing what the NEW sources add that anchor.summary doesn't cover.
    Preserves the original summary (audit-friendly) and lets the user see
    incremental info without the summary "moving" over time.
    """
    if not new_entries or llm_client is None:
        return None
    if not anchor.summary:
        return None

    # Build compact context from new sources' content.
    # REQUIRE actual body content (≥80 chars) — paywall sources like Breakit/DI Digital
    # often deliver only the title via RSS, which confuses the LLM ("give me the article").
    new_blocks = []
    for entry in new_entries[:8]:
        src = entry.get("source", "unknown")
        title = (entry.get("title") or "")[:200]
        summary = (entry.get("summary") or "").strip()[:400]
        if len(summary) >= 80:
            new_blocks.append(f"- {src}: {title}\n  {summary}")

    if not new_blocks:
        # No sources with enough body content — skip entirely so we don't
        # generate "give me content" text. Better to not have a section at all.
        return None

    prompt = f"""You are the morning editor of a tech-intelligence briefing.

Existing article summary:
{(anchor.summary or '')[:1500]}

New sources that reported the same event after the existing summary was written:
{chr(10).join(new_blocks)}

Write 1-3 sentences in English about what the NEW sources add BEYOND what the existing summary already covers.

Rules:
- If new sources only confirm the same facts: write 1 sentence naming who confirms
- If new sources add new info (numbers, actions, reactions): write 2-3 sentences with the concrete details
- No filler phrases ("it is worth noting", "interestingly")
- No reference to "the original text" or "the update" — write it as a mini-report
- No markdown, plain text

What's new:"""

    try:
        from utils import chat_gpt
        text = chat_gpt(
            prompt,
            client=llm_client,
            model=os.getenv("LLM_MODEL", "openai/gpt-oss-120b"),
            temperature=0.3,
            max_tokens=400,
        )
        if text and len(text.strip()) > 20 and "Could not generate" not in text:
            text = re.sub(r'\*{1,3}', '', text).strip()
            return text[:1500]
    except Exception as e:
        logger.warning(f"Increment summary generation failed: {e}")
    return None


def _save_increment_to_update_data(anchor, increment_text: str, new_entries: list) -> None:
    """Spara increment-summary i anchor.update_data['latest_increment'].

    Format:
        update_data = {
            "latest_increment": {
                "added_at": ISO datetime,
                "new_source_count": int,
                "new_sources": [source-namn, ...],
                "summary": text
            }
        }
    """
    existing = anchor.update_data
    if isinstance(existing, str):
        try:
            existing = json.loads(existing)
        except Exception:
            existing = {}
    if not isinstance(existing, dict):
        existing = {}

    new_sources = sorted({e.get("source") for e in new_entries if e.get("source")})

    new_increment = {
        "added_at": datetime.now(pytz.UTC).isoformat(),
        "new_source_count": len(new_entries),
        "new_sources": list(new_sources),
        "summary": increment_text,
    }

    # Bevara historik: flytta tidigare latest_increment till history (max 10)
    history = existing.get("increment_history") or []
    if not isinstance(history, list):
        history = []
    if existing.get("latest_increment"):
        history.append(existing["latest_increment"])
    # Keep only the last 10 to avoid growing too large
    history = history[-10:]

    existing["latest_increment"] = new_increment
    existing["increment_history"] = history
    anchor.update_data = existing


def _regenerate_summary(anchor, absorbed_articles: List, llm_client) -> bool:
    """Run generate_group_summary with ALL original articles.

    Builds pseudo-Article objects per original source so generate_group_summary
    can use them as if they were separate articles.
    """
    try:
        from article_grouping import generate_group_summary
    except Exception as e:
        logger.warning(f"Cannot import generate_group_summary: {e}")
        return False

    # Collect all original articles from anchor + absorbed
    class PseudoArt:
        def __init__(self, title, summary, source):
            self.title = title
            self.summary = summary
            self.source = source

    pseudo_articles = []
    for art in [anchor] + absorbed_articles:
        gt = art.grouped_original_titles or {}
        if isinstance(gt, str):
            try:
                gt = json.loads(gt)
            except Exception:
                gt = {}
        if not isinstance(gt, dict):
            continue
        for source, entries in gt.items():
            if source == 'youtube_videos' or not isinstance(entries, list):
                continue
            for entry in entries:
                if isinstance(entry, dict):
                    pseudo_articles.append(PseudoArt(
                        title=entry.get("title", ""),
                        summary=entry.get("summary", ""),
                        source=source,
                    ))

    if len(pseudo_articles) < 2:
        return False

    new_content = generate_group_summary(pseudo_articles, llm_client)
    if new_content and new_content.get("summary") and new_content["summary"] != "No summary available":
        # Keep anchor.title if it's approved (frozen). Otherwise update.
        if not getattr(anchor, 'approved', False):
            if new_content.get("title"):
                anchor.title = new_content["title"][:255]
            if new_content.get("display_tags"):
                anchor.display_tags = new_content["display_tags"]
            if new_content.get("grouping_tags"):
                anchor.grouping_tags = new_content["grouping_tags"]
        # Summary always updates if we have better data — but URL/title are frozen separately
        anchor.summary = new_content["summary"]
        # Update context_data with new political comparison.
        # NOTE: SQLAlchemy doesn't see mutation of dict values in a JSON column without
        # MutableDict — we must use flag_modified for the commit to
        # include the change.
        from sqlalchemy.orm.attributes import flag_modified
        ctx = anchor.context_data or {}
        if isinstance(ctx, str):
            try:
                ctx = json.loads(ctx)
            except Exception:
                ctx = {}
        if new_content.get("perspective_comparison"):
            ctx["perspective_comparison"] = new_content["perspective_comparison"]
        ctx["last_resummarized_at"] = datetime.now(pytz.UTC).isoformat()
        anchor.context_data = ctx
        flag_modified(anchor, 'context_data')
        return True
    return False


# ============================================================
# Find merge candidates
# ============================================================
def _is_digest_or_recap(article) -> bool:
    """Detect digest/recap/roundup articles that should never participate in merging.

    These articles are by definition multi-topic — clustering them with any
    individual story creates a false "story evolution" timeline that mixes
    unrelated news. Recognised patterns:
      - "Daily Search Forum Recap"
      - "Weekly recap", "Monday roundup"
      - "This week in X"
      - "X newsletter" / "Issue #N"
    """
    title = (article.title or '').lower()
    digest_patterns = (
        'daily search forum recap',
        'weekly recap', 'weekly roundup', 'weekly digest',
        'this week in', 'week in review',
        'newsletter', 'issue #',
        'morning brew', 'morning digest',
        'roundup:', 'recap:',
        'top stories of', 'best of the week',
    )
    return any(p in title for p in digest_patterns)


def find_merge_candidates(session, sbert_model, hours: int = MERGE_TIME_WINDOW_HOURS) -> List[Tuple]:
    """Return list of (article_a, article_b, score) for pairs in or above the uncertainty zone."""
    from models import Article
    from sqlalchemy import not_, or_
    cutoff = datetime.now(pytz.UTC) - timedelta(hours=hours)
    # Sources whose items are atomic events and must never be merged with RSS
    # articles (e.g. a weekly-recap generator or any custom event injector you
    # add downstream). List their source names here. Empty by default.
    custom_event_sources: tuple = ()
    _q = session.query(Article).filter(
        Article.fetched_at >= cutoff,
        Article.excluded == False,  # noqa
    )
    if custom_event_sources:
        _q = _q.filter(
            not_(or_(*(Article.source.like(f'{s}%') for s in custom_event_sources)))
        )
    all_articles = _q.all()

    # Strip digest/recap titles — they're never single-story material and
    # over-cluster with everything because they mention multiple topics.
    articles = [a for a in all_articles if not _is_digest_or_recap(a)]
    if len(articles) < len(all_articles):
        skipped = len(all_articles) - len(articles)
        logger.info(f"[merge candidates] skipped {skipped} digest/recap articles")

    if len(articles) < 2:
        return []

    # Build comparison texts once
    texts = [article_text_for_compare(a) for a in articles]

    # SBERT-embed all at once (much faster than pairwise)
    embeddings = sbert_model.encode(texts, normalize_embeddings=True, show_progress_bar=False)
    sbert_sim = embeddings @ embeddings.T
    np.fill_diagonal(sbert_sim, 0.0)

    # TF-IDF over the entire current corpus (more stable than per-pair local corpus).
    # Tightening to reduce false positives:
    # - min_df=2 in larger corpora → words must appear in at least 2 documents
    # - For small corpora (< 5 documents) TF-IDF falls back to SBERT-only
    #   because TF-IDF gets unstable on small samples.
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.preprocessing import normalize as _norm
    try:
        if len(texts) < 5:
            # For small corpora TF-IDF is unstable → use only SBERT
            tfidf_sim = np.zeros_like(sbert_sim)
        else:
            min_df = 2 if len(texts) >= 10 else 1
            tfidf_mat = TfidfVectorizer(
                max_features=10000,
                ngram_range=(1, 2),
                min_df=min_df,
                max_df=0.85,  # Lowered from 0.95 — excludes more generic industry words
            ).fit_transform(texts)
            tfidf_mat = _norm(tfidf_mat, norm="l2", axis=1)
            tfidf_sim = (tfidf_mat @ tfidf_mat.T).toarray()
            np.fill_diagonal(tfidf_sim, 0.0)
    except Exception:
        tfidf_sim = np.zeros_like(sbert_sim)

    hybrid = 0.7 * sbert_sim + 0.3 * tfidf_sim

    # SBERT floor: prevents TF-IDF dominating when titles share template
    # phrasing (e.g. "300+ Funded {X} Startups {YEAR}"). Pairs below the
    # floor are not the same event regardless of n-gram overlap.
    MERGE_SBERT_FLOOR = float(os.getenv("MERGE_SBERT_FLOOR", "0.65"))

    candidates: List[Tuple] = []
    n = len(articles)
    for i in range(n):
        for j in range(i + 1, n):
            score = float(hybrid[i, j])
            if score < MERGE_LLM_LOWER:
                continue
            if float(sbert_sim[i, j]) < MERGE_SBERT_FLOOR:
                continue
            candidates.append((articles[i], articles[j], score))

    # Sort by score (highest first → safest merges are done first)
    candidates.sort(key=lambda c: c[2], reverse=True)
    return candidates


# ============================================================
# Main cycle
# ============================================================
def run_merge_cycle(session, sbert_model, llm_client, dry_run: bool = False) -> Dict:
    """Run a full cycle: find candidates → LLM arbiter → cluster → merge.

    Returns a dict with merge count, llm calls, errors, etc.
    """
    from models import MergeLog

    started = time.time()
    cycle_id = datetime.now(pytz.UTC).strftime("%Y%m%dT%H%M%S")
    logger.info(f"[merge cycle {cycle_id}] starting (dry_run={dry_run})")

    candidates = find_merge_candidates(session, sbert_model)
    logger.info(f"[merge {cycle_id}] {len(candidates)} candidate pairs in score >= {MERGE_LLM_LOWER}")

    uf = UnionFind()
    llm_calls = 0
    auto_merge_count = 0
    auto_skip_count = 0
    arbiter_yes = 0
    arbiter_no = 0
    arbiter_err = 0

    # NOTE: in this loop Union-Find DECISIONS are logged (decision='auto_merge_high_score' / 'merge' / 'skip').
    # Actual merge executions are logged separately in the cluster loop below with the correct anchor_id.
    # Filter on the decision field when reading MergeLog for audit.
    for article_a, article_b, score in candidates:
        # Auto-merge zon
        if score >= MERGE_AUTO_THRESHOLD:
            uf.union(article_a.id, article_b.id)
            auto_merge_count += 1
            if not dry_run:
                _write_log(session, MergeLog,
                           decision='auto_merge_high_score',
                           score=score,
                           arbiter_used=False,
                           anchor_id=None,  # determined at actual merge
                           absorbed_ids=[article_a.id, article_b.id])
            continue

        # LLM arbiter zone
        if llm_calls >= MERGE_MAX_LLM_CALLS_PER_CYCLE:
            # Skip the rest this cycle — continue next time
            logger.info(f"[merge {cycle_id}] hit max LLM calls cap, deferring rest")
            break

        decision, raw = llm_arbiter_decision(article_a, article_b, llm_client)
        llm_calls += 1

        if decision is True:
            uf.union(article_a.id, article_b.id)
            arbiter_yes += 1
            if not dry_run:
                _write_log(session, MergeLog,
                           decision='merge',
                           score=score,
                           arbiter_used=True,
                           arbiter_model=ARBITER_MODEL,
                           arbiter_response_raw=raw,
                           arbiter_decision='JA',
                           absorbed_ids=[article_a.id, article_b.id])
        elif decision is False:
            arbiter_no += 1
            if not dry_run:
                _write_log(session, MergeLog,
                           decision='skip',
                           score=score,
                           arbiter_used=True,
                           arbiter_model=ARBITER_MODEL,
                           arbiter_response_raw=raw,
                           arbiter_decision='NEJ',
                           absorbed_ids=[article_a.id, article_b.id])
        else:
            arbiter_err += 1
            if not dry_run:
                _write_log(session, MergeLog,
                           decision='skip',
                           score=score,
                           arbiter_used=True,
                           arbiter_model=ARBITER_MODEL,
                           arbiter_response_raw=raw,
                           arbiter_decision='ERROR',
                           absorbed_ids=[article_a.id, article_b.id],
                           notes='LLM error or ambivalent — skip for safety')

    # Commit logs before merges
    if not dry_run:
        try:
            session.commit()
        except SQLAlchemyError as e:
            session.rollback()
            logger.exception(f"[merge {cycle_id}] log commit failed")

    # Execute merges over Union-Find clusters
    clusters = uf.clusters()
    cluster_count = sum(1 for c in clusters.values() if len(c) > 1)
    logger.info(f"[merge {cycle_id}] {cluster_count} clusters to merge")

    merges_done = 0
    rollbacks = 0
    for root, ids in clusters.items():
        if len(ids) < 2:
            continue

        # Auto-rollback: umbrella event check
        # Refresh from DB on each cluster — previous merges may have
        # deleted articles in this cluster. Log if we lose any.
        from models import Article
        articles = session.query(Article).filter(Article.id.in_(ids)).all()
        if not articles:
            continue
        if len(articles) < len(ids):
            missing = set(ids) - {a.id for a in articles}
            logger.warning(
                f"[merge {cycle_id}] cluster {root}: {len(missing)} articles "
                f"missing in DB (deleted in earlier cluster) — continuing with {len(articles)}"
            )

        # Count unique sources in cluster (for umbrella detection)
        unique_sources = set()
        for a in articles:
            gt = a.grouped_original_titles or {}
            if isinstance(gt, str):
                try:
                    gt = json.loads(gt)
                except Exception:
                    gt = {}
            if isinstance(gt, dict):
                unique_sources.update(gt.keys())

        if len(unique_sources) > MERGE_MAX_CLUSTER_SIZE:
            rollbacks += 1
            logger.warning(f"[merge {cycle_id}] rollback cluster (>{MERGE_MAX_CLUSTER_SIZE} sources): {ids}")
            if not dry_run:
                _write_log(session, MergeLog,
                           decision='rollback',
                           score=None,
                           arbiter_used=False,
                           absorbed_ids=ids,
                           final_source_count=len(unique_sources),
                           notes=f'Auto-rollback: cluster with {len(unique_sources)} sources assumed to be an umbrella')
                session.commit()
            continue

        try:
            anchor, others = pick_anchor(articles)
            if dry_run:
                logger.info(f"[merge {cycle_id} DRY] anchor={anchor.id} ({anchor.title[:40]}) absorbs {[o.id for o in others]}")
                continue

            result = merge_into_anchor(anchor, others, session, llm_client=llm_client)
            session.flush()

            # Audit log for the merge itself
            _write_log(session, MergeLog,
                       decision='merge',
                       score=None,
                       arbiter_used=False,
                       anchor_id=anchor.id,
                       anchor_was_approved=result["anchor_was_approved"],
                       absorbed_ids=result["absorbed_ids"],
                       final_source_count=result["post_source_count"],
                       notes=(f'Resummarized={result["summary_regenerated"]}, '
                              f'sources {result["pre_source_count"]}→{result["post_source_count"]}'))
            session.commit()
            merges_done += 1
        except SQLAlchemyError as e:
            session.rollback()
            logger.exception(f"[merge {cycle_id}] merge failed for cluster {ids}")
        except Exception as e:
            session.rollback()
            logger.exception(f"[merge {cycle_id}] unexpected error in cluster {ids}")

    # End: auto-approve candidates (after merges are done)
    auto_approved = 0
    if not dry_run:
        try:
            auto_approved = auto_approve_eligible_articles(session)
        except Exception as e:
            logger.exception(f"[merge {cycle_id}] auto-approve sweep failed")

    elapsed = time.time() - started
    summary = {
        "cycle_id": cycle_id,
        "candidates": len(candidates),
        "auto_merge_pairs": auto_merge_count,
        "llm_calls": llm_calls,
        "arbiter_yes": arbiter_yes,
        "arbiter_no": arbiter_no,
        "arbiter_err": arbiter_err,
        "clusters": cluster_count,
        "merges_done": merges_done,
        "rollbacks": rollbacks,
        "auto_approved": auto_approved,
        "elapsed_seconds": round(elapsed, 1),
        "dry_run": dry_run,
    }
    logger.info(f"[merge {cycle_id}] DONE {summary}")
    return summary


def _write_log(session, MergeLog, **kwargs):
    """Helper to write a MergeLog row without crashing the whole cycle if it fails."""
    try:
        log = MergeLog(**kwargs)
        session.add(log)
    except Exception as e:
        logger.warning(f"MergeLog write failed (non-critical): {e}")


def maybe_auto_approve(article, session) -> bool:
    """Auto-approve a pending article if criteria are met.

    AUTO-APPROVE-MODE (default): approve everything that isn't skip/excluded.
    Dev/tech news is often single-source (Patchstack report, Anthropic SDK release,
    PHP changelog) — Allsikt's 3-sources threshold would hide 90% of the feed.

    Disable with AUTO_APPROVE_ALL=0 to return to the Allsikt threshold.

    Allsikt mode (AUTO_APPROVE_ALL=0):
      A) sources >= AUTO_APPROVE_MIN_SOURCES (3) AND ai_score >= 0.60
      B) sources >= AUTO_APPROVE_HIGH_SOURCES (5) AND ai_score >= 0.30
    """
    if not AUTO_APPROVE_ENABLED:
        return False
    if getattr(article, 'approved', False):
        return False
    if getattr(article, 'excluded', False):
        return False
    if getattr(article, 'status', None) == 'rejected':
        return False

    # Allsikt skip: articles flagged "skip" by the LLM are not approved
    if getattr(article, 'action_signal', None) == 'skip':
        return False

    auto_approve_all = os.getenv("AUTO_APPROVE_ALL", "1") == "1"
    if auto_approve_all:
        article.approved = True
        article.status = 'approved'
        article.has_unreviewed_updates = False
        article.last_updated = datetime.now(pytz.UTC)
        return True

    # Count unique sources (threshold mode)
    gt = article.grouped_original_titles or {}
    if isinstance(gt, str):
        try:
            gt = json.loads(gt)
        except Exception:
            gt = {}
    unique_sources = len([s for s in gt.keys() if s != 'youtube_videos']) if isinstance(gt, dict) else 0
    score = article.ai_score or 0.0

    standard_path = (
        unique_sources >= AUTO_APPROVE_MIN_SOURCES
        and score >= AUTO_APPROVE_MIN_SCORE
    )
    sources_trump_path = (
        unique_sources >= AUTO_APPROVE_HIGH_SOURCES
        and score >= AUTO_APPROVE_HIGH_SOURCES_MIN_SCORE
    )

    if not (standard_path or sources_trump_path):
        return False

    article.approved = True
    article.status = 'approved'
    article.has_unreviewed_updates = False
    if score >= 0.7 or unique_sources >= AUTO_APPROVE_HIGH_SOURCES:
        article.ai_status = 'important'
    article.last_updated = datetime.now(pytz.UTC)
    return True


def auto_approve_eligible_articles(session) -> int:
    """Sweep alla pending-artiklar och auto-approve de som uppfyller kriterier.

    Runs at the end of each merge cycle. Returns the number of articles approved.
    """
    if not AUTO_APPROVE_ENABLED:
        return 0

    from models import Article, MergeLog

    # auto-approve-all mode: skip the ai_score filter (many articles have ai_score=NULL
    # or a low score because the scorer flags vendor blogs as promotional).
    auto_approve_mode = os.getenv("AUTO_APPROVE_ALL", "1") == "1"
    base_q = session.query(Article).filter(
        Article.approved == False,  # noqa
        Article.excluded == False,  # noqa
    )
    if not auto_approve_mode:
        min_score = min(AUTO_APPROVE_MIN_SCORE, AUTO_APPROVE_HIGH_SOURCES_MIN_SCORE)
        base_q = base_q.filter(Article.ai_score >= min_score)
    candidates = base_q.all()

    approved_count = 0
    for art in candidates:
        if maybe_auto_approve(art, session):
            approved_count += 1
            _write_log(session, MergeLog,
                       decision='auto_approve',
                       score=art.ai_score,
                       arbiter_used=False,
                       anchor_id=art.id,
                       anchor_was_approved=True,  # it is now
                       absorbed_ids=[],
                       final_source_count=len([s for s in (art.grouped_original_titles or {}).keys() if s != 'youtube_videos']),
                       notes=f'Auto-approved: ai_score={art.ai_score:.2f}')

    if approved_count > 0:
        try:
            session.commit()
            logger.info(f"Auto-approved {approved_count} articles")
        except SQLAlchemyError as e:
            session.rollback()
            logger.exception("Failed to commit auto-approve batch")
            approved_count = 0

    return approved_count
