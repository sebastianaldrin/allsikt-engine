"""intel.py — core module for Intel's extra data layer.

LLM cost tracking, stack extraction, deadline parsing, enrichment, and
all aggregation functions that power the /intel panel.

Nothing here touches Allsikt's existing pipeline — additions only.
"""
from __future__ import annotations
import os
import re
import time
import json
import logging
from datetime import datetime, timedelta
from typing import Optional

import pytz

logger = logging.getLogger(__name__)

# ────────────────────────────────────────────────────────────────────
# Stack extraction from title + summary
# ────────────────────────────────────────────────────────────────────
STACK_PATTERNS = {
    # Languages & runtimes
    "Python":      r"\bpython\b",
    "TypeScript":  r"\btypescript\b",
    "JavaScript":  r"\bjavascript\b",
    "Node.js":     r"\bnode\.?js\b|\bnodejs\b",
    "Go":          r"\bgolang\b|\bgo\s\d",
    "Rust":        r"\brust\b",
    "PHP":         r"\bphp\s?\d|\bphp-",
    # Frameworks
    "React":       r"\breact\b",
    "Next.js":     r"\bnext\.?js\b",
    "Vue":         r"\bvue(\.js)?\b",
    "Svelte":      r"\bsvelte(kit)?\b",
    "Django":      r"\bdjango\b",
    "FastAPI":     r"\bfastapi\b",
    "Rails":       r"\bruby on rails\b|\brails\b",
    # Data
    "Postgres":    r"\bpostgres(ql)?\b",
    "Redis":       r"\bredis\b",
    "MongoDB":     r"\bmongodb\b",
    # Infra / hosting
    "Docker":      r"\bdocker\b",
    "Kubernetes":  r"\bkubernetes\b|\bk8s\b",
    "Terraform":   r"\bterraform\b",
    "Cloudflare":  r"\bcloudflare\b",
    "Vercel":      r"\bvercel\b",
    "AWS":         r"\baws\b|\bamazon web services\b",
    # AI
    "Claude":      r"\bclaude\b",
    "Anthropic":   r"\banthropic\b",
    "OpenAI":      r"\bopenai\b|\bgpt-?\d?\b",
    "Llama":       r"\bllama[- ]?\d?\b",
    "DeepSeek":    r"\bdeepseek\b",
    # Payments / commerce
    "Stripe":      r"\bstripe\b",
    # Security
    "Snyk":        r"\bsnyk\b",
}

# CVE-ID extraction. Format: CVE-YYYY-NNNN[NNN]. Keep uppercase in the output
# so the template can string-compare and link to NVD.
CVE_PATTERN = re.compile(r"\bCVE-\d{4}-\d{4,7}\b", re.IGNORECASE)


def extract_cves(text: str) -> list:
    """Pull unique CVE-IDs from text. Returns a sorted, uppercased list."""
    if not text:
        return []
    return sorted({m.group(0).upper() for m in CVE_PATTERN.finditer(text)})


def extract_stack_tags(title: str, summary: str = "", tldr: str = "",
                       original_text: str = "") -> list:
    """Extract stack tags + CVE-IDs.

    CVE-IDs are also scanned in original_text because LLM output often
    strips them from summary/tldr.
    """
    text = f"{title} {summary} {tldr}"
    text_lower = text.lower()
    found = []
    for tag, pat in STACK_PATTERNS.items():
        if re.search(pat, text_lower, re.IGNORECASE):
            found.append(tag)
    # CVE-IDs from full text + original_text (the LLM may have stripped them)
    found.extend(extract_cves(f"{text} {original_text}"))
    return found[:15]


# ────────────────────────────────────────────────────────────────────
# Version extraction (e.g. "React 19", "Python 3.13")
# ────────────────────────────────────────────────────────────────────
def extract_versions(text: str) -> dict:
    """Find product + version mentions. Returns {product: version_string}."""
    pattern = re.compile(
        r"\b(React|Next\.?js|Vue|Node|Python|PHP|Go|Rust|Postgres|Redis|"
        r"Docker|Kubernetes|Cloudflare|Stripe|Claude|GPT|Llama|DeepSeek)\s+"
        r"(\d+(?:\.\d+){0,2})",
        re.IGNORECASE
    )
    out = {}
    for m in pattern.finditer(text or ""):
        product = m.group(1)
        version = m.group(2)
        out[product] = version
    return out


# ────────────────────────────────────────────────────────────────────
# Deadline parsing from what_to_do_now
# ────────────────────────────────────────────────────────────────────
# English month names (primary). Swedish kept for backward compat with old data.
ENGLISH_MONTHS = {
    'january': 1, 'february': 2, 'march': 3, 'april': 4, 'may': 5, 'june': 6,
    'july': 7, 'august': 8, 'september': 9, 'october': 10, 'november': 11, 'december': 12,
    'jan': 1, 'feb': 2, 'mar': 3, 'apr': 4, 'jun': 6, 'jul': 7, 'aug': 8,
    'sep': 9, 'sept': 9, 'oct': 10, 'nov': 11, 'dec': 12,
}
MONTHS = ENGLISH_MONTHS


def extract_deadline(action_text: str, ref_date: Optional[datetime] = None) -> Optional[datetime]:
    """Try to extract a date/deadline from the what_to_do_now field.

    Handles:
      - "by May 13" / "before May 13"   → May 13 this year (or next year if passed)
      - "May 13" / "13 May"             → same
      - "by 2026-05-13"                 → ISO
      - "within 7 days" / "in 7 days"   → ref_date + 7d
      - "next sprint" / "next week"     → +14d / +7d
      - "tomorrow" / "today"            → +1d / +8h
    Returns tz-aware UTC datetime.
    """
    if not action_text:
        return None
    txt = action_text.lower()
    ref = ref_date or datetime.now(pytz.UTC)

    # ISO date YYYY-MM-DD
    m = re.search(r'(\d{4})-(\d{2})-(\d{2})', txt)
    if m:
        try:
            return datetime(int(m.group(1)), int(m.group(2)), int(m.group(3)), tzinfo=pytz.UTC)
        except ValueError:
            pass

    month_alt = '|'.join(sorted(MONTHS.keys(), key=len, reverse=True))

    # "May 13" / "by May 13" (English: month-day order)
    m = re.search(r'\b(' + month_alt + r')\s+(\d{1,2})\b', txt)
    if m:
        month = MONTHS[m.group(1)]
        day = int(m.group(2))
        year = ref.year
        try:
            d = datetime(year, month, day, tzinfo=pytz.UTC)
            if d < ref:
                d = datetime(year + 1, month, day, tzinfo=pytz.UTC)
            return d
        except ValueError:
            pass

    # "13 May" (European: day-month order)
    m = re.search(r'(\d{1,2})\s+(' + month_alt + r')\b', txt)
    if m:
        day = int(m.group(1))
        month = MONTHS[m.group(2)]
        year = ref.year
        try:
            d = datetime(year, month, day, tzinfo=pytz.UTC)
            if d < ref:
                d = datetime(year + 1, month, day, tzinfo=pytz.UTC)
            return d
        except ValueError:
            pass

    # "within N days" / "in N days"
    m = re.search(r'(?:within|in)\s+(\d+)\s+days?\b', txt)
    if m:
        return ref + timedelta(days=int(m.group(1)))

    # Sprint / week / day phrases
    if 'next sprint' in txt:
        return ref + timedelta(days=14)
    if 'next week' in txt:
        return ref + timedelta(days=7)
    if 'tomorrow' in txt:
        return ref + timedelta(days=1)
    if re.search(r'\btoday\b', txt):
        return ref + timedelta(hours=8)

    return None


# ────────────────────────────────────────────────────────────────────
# Aggregations (for the intel panel)
# ────────────────────────────────────────────────────────────────────
def per_source_stats(session, days: int = 7):
    """Per-source stats: avg relevance, urgent rate, vendor-bias rate."""
    from models import Article
    from collections import defaultdict
    cutoff = datetime.now(pytz.UTC) - timedelta(days=days)
    rows = session.query(Article).filter(
        Article.fetched_at >= cutoff,
        Article.excluded == False,
    ).all()

    per_src = defaultdict(lambda: {
        'count': 0, 'sum_rel': 0, 'urgent': 0,
        'pos': 0, 'neg': 0, 'neu': 0,
    })
    for a in rows:
        s = per_src[a.source or '?']
        s['count'] += 1
        s['sum_rel'] += a.relevance_score or 0
        if a.action_signal == 'urgent':
            s['urgent'] += 1
        if a.sentiment_label == 'positive': s['pos'] += 1
        elif a.sentiment_label == 'negative': s['neg'] += 1
        elif a.sentiment_label == 'neutral': s['neu'] += 1

    out = []
    for src, s in per_src.items():
        n = s['count']
        avg_rel = s['sum_rel'] / n if n else 0
        akut_rate = s['urgent'] / n if n else 0
        sentiment_total = s['pos'] + s['neg'] + s['neu']
        positive_rate = s['pos'] / sentiment_total if sentiment_total else 0
        # Vendor-bias-flag: if >70% positive = likely vendor/marketing material
        bias_flag = positive_rate >= 0.70 and sentiment_total >= 3
        out.append({
            'source': src,
            'count': n,
            'avg_relevance': round(avg_rel, 1),
            'akut_count': s['urgent'],
            'akut_rate_pct': round(akut_rate * 100, 1),
            'positive_rate_pct': round(positive_rate * 100, 1),
            'vendor_bias_flag': bias_flag,
        })
    out.sort(key=lambda x: -x['avg_relevance'])
    return out


def velocity_trends(session, lookback_weeks: int = 2):
    """Tag velocity: how fast each tag is growing or shrinking."""
    from models import Article
    from collections import Counter
    now = datetime.now(pytz.UTC)
    week_ago = now - timedelta(days=7)
    two_weeks_ago = now - timedelta(days=14)

    this_week = session.query(Article).filter(
        Article.fetched_at >= week_ago, Article.excluded == False
    ).all()
    last_week = session.query(Article).filter(
        Article.fetched_at >= two_weeks_ago,
        Article.fetched_at < week_ago,
        Article.excluded == False
    ).all()

    def count_tags(articles):
        c = Counter()
        # Stopwords: English primary, Swedish kept for legacy data
        stopwords = {
            # English
            'and', 'or', 'for', 'to', 'with', 'from', 'the', 'that', 'this',
            'an', 'of', 'in', 'on', 'at', 'by', 'as', 'is',
            # Swedish (legacy)
            'the', 'a', 'an', 'and', 'or', 'for', 'to', 'with', 'of', 'in', 'on',
        }
        for a in articles:
            if a.display_tags:
                for t in [t.strip().lower() for t in a.display_tags.split(',') if t.strip()]:
                    if len(t) > 2 and t not in stopwords:
                        c[t] += 1
        return c

    this_c = count_tags(this_week)
    last_c = count_tags(last_week)

    rows = []
    for tag, this_n in this_c.most_common(40):
        last_n = last_c.get(tag, 0)
        if last_n == 0:
            velocity = 999 if this_n >= 2 else 0  # new tag = infinite acceleration
            label = 'NEW'
        else:
            velocity = round((this_n - last_n) / last_n * 100, 0)
            label = 'UP' if velocity > 30 else ('DOWN' if velocity < -30 else 'STABLE')
        rows.append({
            'tag': tag, 'this_week': this_n, 'last_week': last_n,
            'velocity_pct': velocity, 'label': label,
        })
    rows.sort(key=lambda x: -x['velocity_pct'] if x['velocity_pct'] != 999 else 999999, reverse=False)
    rows.sort(key=lambda x: (x['label'] == 'NEW', -x['this_week']), reverse=True)
    return rows[:20]


def action_completion_stats(session, days: int = 30):
    """Action tracking: how many flagged actions actually get done?"""
    from models import Article
    cutoff = datetime.now(pytz.UTC) - timedelta(days=days)
    base = session.query(Article).filter(
        Article.fetched_at >= cutoff,
        Article.excluded == False,
        Article.action_signal != 'skip',
    )
    total = base.count()
    done = base.filter(Article.marked_done == True).count()
    overdue = base.filter(
        Article.marked_done == False,
        Article.action_deadline != None,  # noqa
        Article.action_deadline < datetime.now(pytz.UTC)
    ).count()

    # Per signal-typ
    per_signal = {}
    for sig in ('urgent', 'claude-update', 'next-sprint', 'good-to-know'):
        q = base.filter(Article.action_signal == sig)
        n = q.count()
        d = q.filter(Article.marked_done == True).count()
        per_signal[sig] = {
            'total': n, 'done': d,
            'completion_rate_pct': round(d / n * 100, 1) if n else 0,
        }

    return {
        'total_actions': total,
        'done': done,
        'completion_rate_pct': round(done / total * 100, 1) if total else 0,
        'overdue': overdue,
        'per_signal': per_signal,
    }


# ────────────────────────────────────────────────────────────────────
# External enrichment (best-effort, cachat)
# ────────────────────────────────────────────────────────────────────
_enrichment_cache = {}  # {key: (timestamp, data)}

def github_repo_stars(repo: str) -> Optional[dict]:
    """Fetch GitHub star count (unauthenticated — public rate limit). Cached 1h."""
    import urllib.request
    cache_key = f"gh:{repo}"
    now = time.time()
    if cache_key in _enrichment_cache:
        ts, data = _enrichment_cache[cache_key]
        if now - ts < 3600:
            return data
    try:
        req = urllib.request.Request(
            f"https://api.github.com/repos/{repo}",
            headers={"User-Agent": "AllsiktIntel/1.0", "Accept": "application/vnd.github+json"},
        )
        with urllib.request.urlopen(req, timeout=5) as r:
            data = json.loads(r.read())
        result = {
            'stars': data.get('stargazers_count'),
            'forks': data.get('forks_count'),
            'open_issues': data.get('open_issues_count'),
            'last_push': data.get('pushed_at'),
        }
        _enrichment_cache[cache_key] = (now, result)
        return result
    except Exception as e:
        logger.warning(f"github_repo_stars({repo}) failed: {e}")
        return None


def hn_discussion(url: str) -> Optional[dict]:
    """Search Hacker News (Algolia) for the article URL -> discussion link + count."""
    import urllib.request
    cache_key = f"hn:{url}"
    now = time.time()
    if cache_key in _enrichment_cache:
        ts, data = _enrichment_cache[cache_key]
        if now - ts < 1800:  # 30 min cache
            return data
    try:
        import urllib.parse
        q = urllib.parse.quote(url)
        api = f"https://hn.algolia.com/api/v1/search?query={q}&restrictSearchableAttributes=url&hitsPerPage=3"
        with urllib.request.urlopen(api, timeout=5) as r:
            data = json.loads(r.read())
        hits = data.get('hits', [])
        if not hits:
            result = {'found': False}
        else:
            # take the top result — highest 'points' first
            top = sorted(hits, key=lambda h: -(h.get('points') or 0))[0]
            result = {
                'found': True,
                'points': top.get('points'),
                'num_comments': top.get('num_comments'),
                'hn_url': f"https://news.ycombinator.com/item?id={top['objectID']}",
                'title': top.get('title'),
                'created_at': top.get('created_at'),
            }
        _enrichment_cache[cache_key] = (now, result)
        return result
    except Exception as e:
        logger.warning(f"hn_discussion({url}) failed: {e}")
        return None


def reddit_mentions(url: str) -> Optional[dict]:
    """Search Reddit for the article URL -> thread + score."""
    import urllib.request, urllib.parse
    cache_key = f"reddit:{url}"
    now = time.time()
    if cache_key in _enrichment_cache:
        ts, data = _enrichment_cache[cache_key]
        if now - ts < 1800:
            return data
    try:
        q = urllib.parse.quote(f"url:{url}")
        api = f"https://www.reddit.com/search.json?q={q}&limit=3&sort=top"
        req = urllib.request.Request(api, headers={"User-Agent": "AllsiktIntel/1.0"})
        with urllib.request.urlopen(req, timeout=5) as r:
            data = json.loads(r.read())
        children = data.get('data', {}).get('children', [])
        if not children:
            result = {'found': False}
        else:
            top = max(children, key=lambda c: c.get('data', {}).get('score', 0))
            d = top.get('data', {})
            result = {
                'found': True,
                'score': d.get('score'),
                'num_comments': d.get('num_comments'),
                'reddit_url': "https://www.reddit.com" + d.get('permalink', ''),
                'subreddit': d.get('subreddit'),
                'title': d.get('title'),
            }
        _enrichment_cache[cache_key] = (now, result)
        return result
    except Exception as e:
        logger.warning(f"reddit_mentions({url}) failed: {e}")
        return None


def stack_pulse_for_articles(articles_query, top_n=5):
    """Aggregate stack_tags across the query articles, fetch GitHub stars
    for the most-mentioned repos. Powers the 'this week's pulse' widget."""
    from collections import Counter
    STACK_REPOS = {
        "React": "facebook/react",
        "Next.js": "vercel/next.js",
        "Vue": "vuejs/core",
        "Svelte": "sveltejs/svelte",
        "Django": "django/django",
        "FastAPI": "fastapi/fastapi",
        "Kubernetes": "kubernetes/kubernetes",
        "Llama": "meta-llama/llama-models",
        "Anthropic": "anthropics/anthropic-sdk-python",
        "Claude": "anthropics/claude-code",
        "DeepSeek": "deepseek-ai/DeepSeek-V3",
        "OpenAI": "openai/openai-python",
    }
    counter = Counter()
    for art in articles_query:
        if art.stack_tags:
            for t in art.stack_tags:
                if t in STACK_REPOS:
                    counter[t] += 1
    top = counter.most_common(top_n)
    out = []
    for tag, mention_count in top:
        repo = STACK_REPOS[tag]
        gh = github_repo_stars(repo)
        if gh:
            out.append({
                'tag': tag, 'repo': repo,
                'mentions': mention_count,
                'stars': gh.get('stars'),
                'forks': gh.get('forks'),
                'last_push': gh.get('last_push'),
            })
    return out


def npm_downloads(package: str) -> Optional[dict]:
    """Fetch NPM downloads for the last week. Cached 1h."""
    import urllib.request
    cache_key = f"npm:{package}"
    now = time.time()
    if cache_key in _enrichment_cache:
        ts, data = _enrichment_cache[cache_key]
        if now - ts < 3600:
            return data
    try:
        url = f"https://api.npmjs.org/downloads/point/last-week/{package}"
        with urllib.request.urlopen(url, timeout=5) as r:
            data = json.loads(r.read())
        result = {'downloads_last_week': data.get('downloads')}
        _enrichment_cache[cache_key] = (now, result)
        return result
    except Exception as e:
        logger.warning(f"npm_downloads({package}) failed: {e}")
        return None
