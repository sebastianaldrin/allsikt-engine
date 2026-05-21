"""html_scraper.py — fallback scraper for sources without an RSS feed.

Many modern sites (Webflow/Framer/Substack frontends/custom) have
no RSS. This module fetches the blog-index page, extracts article
links via BeautifulSoup, fetches each article and returns entries in
the same format as feedparser.

Usage:
    from html_scraper import scrape_blog
    entries = scrape_blog("Marketing Examples", "https://marketingexamples.com")
    # entries = [{title, link, content, published, ...}]
"""
from __future__ import annotations
import logging
import re
import time
from datetime import datetime
from typing import List, Dict, Optional
from urllib.parse import urljoin, urlparse

import pytz
import requests
from bs4 import BeautifulSoup

logger = logging.getLogger(__name__)

UA = {
    "User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
                  "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36"
}

# Per-source config: which selector identifies an article link on the blog index?
SCRAPER_CONFIGS = {
    # Copywriting / writing
    "Marketing Examples": {
        "url": "https://marketingexamples.com/",
        "link_selector": "a[href*='/marketing/'], a[href*='/copywriting/'], a[href*='/branding/']",
        "title_selector": "h1, [data-rt-title]",
        "content_selector": "article, .blog-post-content, main",
    },
    "Copyhackers": {
        "url": "https://copyhackers.com/blog/",
        "link_selector": "h2.entry-title a, .post-title a",
        "title_selector": "h1.entry-title, h1",
        "content_selector": "article .entry-content, .post-content",
    },
    "Animalz Blog": {
        "url": "https://www.animalz.co/blog/",
        "link_selector": "a[href*='/blog/']:not([href$='/blog/'])",
        "title_selector": "h1",
        "content_selector": "article, main",
    },
    "Very Good Copy": {
        "url": "https://verygoodcopy.com/",
        "link_selector": "a[href*='/blog/'], h3 a",
        "title_selector": "h1",
        "content_selector": "main, article",
    },

    # CRO / Conversion
    "CXL Institute": {
        "url": "https://cxl.com/blog/",
        "link_selector": ".post-title a, h2 a",
        "title_selector": "h1.entry-title, h1",
        "content_selector": "article .entry-content, .post-content",
    },
    "Baymard Institute": {
        "url": "https://baymard.com/blog",
        "link_selector": "a[href*='/blog/']:not([href='/blog'])",
        "title_selector": "h1",
        "content_selector": "article, main",
    },
    "GoodUI": {
        "url": "https://goodui.org/",
        "link_selector": "a[href*='/leaks/'], a[href*='/articles/']",
        "title_selector": "h1, h2",
        "content_selector": "article, main, .content",
    },

    # Support / CX
    "Zendesk Blog": {
        "url": "https://www.zendesk.com/blog/",
        "link_selector": "a[href*='/blog/']:not([href$='/blog/'])",
        "title_selector": "h1",
        "content_selector": "article, main, .blog-post",
    },
    "Help Scout": {
        "url": "https://www.helpscout.com/blog/",
        "link_selector": ".post-title a, h2 a",
        "title_selector": "h1",
        "content_selector": "article, main",
    },
    "Front Blog": {
        "url": "https://front.com/blog",
        "link_selector": "a[href*='/blog/']:not([href$='/blog'])",
        "title_selector": "h1",
        "content_selector": "article, main",
    },

    # Ads
    "LinkedIn Marketing": {
        "url": "https://www.linkedin.com/business/marketing/blog",
        "link_selector": "a[href*='/business/marketing/blog/']",
        "title_selector": "h1",
        "content_selector": "article, main",
    },
    "Marketing Brew": {
        "url": "https://www.marketingbrew.com/stories",
        "link_selector": "a[href*='/stories/']",
        "title_selector": "h1",
        "content_selector": "article, main",
    },

    # ─── Added 2026-05-11: fill source gaps for SMB tech personas where RSS is dead/missing ───

    # Backend — Bun runtime (RSS dead at bun.com/blog/rss.xml)
    "Bun Blog": {
        "url": "https://bun.com/blog",
        "link_selector": "a[href*='/blog/']:not([href$='/blog']):not([href$='/blog/'])",
        "title_selector": "h1",
        "content_selector": "article, main",
    },

    # DevOps — Pulumi IaC blog (RSS dead at pulumi.com/blog/feed.xml)
    "Pulumi Blog": {
        "url": "https://www.pulumi.com/blog/",
        "link_selector": "a[href*='/blog/']:not([href$='/blog/'])",
        "title_selector": "h1",
        "content_selector": "article, main, .post-content",
    },

    # Data — Snowflake (no RSS exposed)
    # NB: Snowflake is a SPA — actual content lives inside #spa-root, not article/main.
    # link_selector excludes /authors/ pages which would otherwise be picked up.
    "Snowflake Blog": {
        "url": "https://www.snowflake.com/en/blog/",
        "link_selector": "a[href*='/en/blog/']:not([href$='/en/blog/']):not([href*='/authors/']):not([href*='/category/'])",
        "title_selector": "h1",
        "content_selector": "#spa-root, article, main",
    },

    # AI — Anthropic news / Claude releases / policy (no RSS)
    "Anthropic News": {
        "url": "https://www.anthropic.com/news",
        "link_selector": "a[href*='/news/']:not([href$='/news'])",
        "title_selector": "h1",
        "content_selector": "article, main",
    },

    # Startup — EU/Nordic tech-startup news (no clean RSS)
    "Tech.eu": {
        "url": "https://tech.eu/",
        "link_selector": "a[href*='/2026/'], a[href*='/2025/'], a[href*='/2024/']",
        "title_selector": "h1",
        "content_selector": "article, main, .post-content",
    },

    # Frontend — Tailwind CSS blog (RSS dead at tailwindcss.com/blog/feed.xml)
    "Tailwind Blog": {
        "url": "https://tailwindcss.com/blog",
        "link_selector": "a[href*='/blog/']:not([href$='/blog']):not([href$='/blog/'])",
        "title_selector": "h1",
        "content_selector": "article, main",
    },
}


def _absolute_url(base: str, link: str) -> str:
    return urljoin(base, link)


def _is_internal(base: str, link: str) -> bool:
    try:
        b = urlparse(base).netloc.lower()
        l = urlparse(_absolute_url(base, link)).netloc.lower()
        return b == l
    except Exception:
        return False


def _extract_text(soup_element) -> str:
    if not soup_element:
        return ""
    for tag in soup_element.find_all(["script", "style", "noscript", "iframe"]):
        tag.decompose()
    return soup_element.get_text(separator=" ", strip=True)


def _fetch(url: str, timeout: int = 12) -> Optional[BeautifulSoup]:
    try:
        r = requests.get(url, headers=UA, timeout=timeout)
        if r.status_code != 200:
            return None
        return BeautifulSoup(r.text, "lxml")
    except Exception as e:
        logger.warning(f"_fetch({url}) failed: {e}")
        return None


def scrape_blog(name: str, max_articles: int = 8) -> List[Dict]:
    """Scrape en blog-index och returnera entries i feedparser-format.

    Returnerar tom lista vid fel — bryter aldrig pipeline.
    """
    cfg = SCRAPER_CONFIGS.get(name)
    if not cfg:
        return []

    index_soup = _fetch(cfg["url"])
    if not index_soup:
        return []

    base = cfg["url"]
    seen_urls = set()
    article_links = []

    for a in index_soup.select(cfg["link_selector"]):
        href = a.get("href")
        if not href:
            continue
        full = _absolute_url(base, href)
        if not _is_internal(base, href):
            continue
        if full in seen_urls or full == base.rstrip("/") or full == base:
            continue
        # Skip pagination/category-pages
        if any(x in full for x in ("/page/", "/category/", "/tag/", "/author/")):
            continue
        seen_urls.add(full)
        article_links.append(full)
        if len(article_links) >= max_articles:
            break

    entries = []
    now = datetime.now(pytz.UTC)

    for link in article_links:
        try:
            article_soup = _fetch(link, timeout=10)
            if not article_soup:
                continue

            # Title
            title = None
            og_title = article_soup.find("meta", property="og:title")
            if og_title and og_title.get("content"):
                title = og_title["content"].strip()
            else:
                title_el = article_soup.select_one(cfg.get("title_selector", "h1"))
                if title_el:
                    title = title_el.get_text(strip=True)

            if not title or len(title) < 5:
                continue

            # Description / lede
            description = None
            og_desc = article_soup.find("meta", property="og:description")
            if og_desc and og_desc.get("content"):
                description = og_desc["content"].strip()

            # Content
            content_el = article_soup.select_one(cfg.get("content_selector", "article"))
            if not content_el:
                content_el = article_soup.find("main") or article_soup.find("article")
            content_text = _extract_text(content_el) if content_el else (description or "")
            content_text = content_text[:15000]
            if len(content_text) < 100:
                continue

            # Published date — best-effort
            pub_date = None
            for prop in ("article:published_time", "og:article:published_time"):
                m = article_soup.find("meta", property=prop)
                if m and m.get("content"):
                    try:
                        pub_date = datetime.fromisoformat(m["content"].replace("Z", "+00:00"))
                        break
                    except Exception:
                        pass
            if not pub_date:
                # Try to find <time datetime="...">
                tm = article_soup.find("time")
                if tm and tm.get("datetime"):
                    try:
                        pub_date = datetime.fromisoformat(tm["datetime"].replace("Z", "+00:00"))
                    except Exception:
                        pass
            if not pub_date:
                pub_date = now  # default

            # Author
            author = None
            og_author = article_soup.find("meta", property="article:author") \
                        or article_soup.find("meta", attrs={"name": "author"})
            if og_author and og_author.get("content"):
                author = og_author["content"].strip()[:255]

            # Image (OG)
            image_url = None
            og_img = article_soup.find("meta", property="og:image")
            if og_img and og_img.get("content"):
                image_url = og_img["content"]

            entries.append({
                "title": title[:500],
                "link": link,
                "published": pub_date.isoformat(),
                "summary": description or content_text[:500],
                "content": content_text,
                "author": author,
                "image_url": image_url,
            })

            time.sleep(0.5)  # be polite to the site
        except Exception as e:
            logger.warning(f"scrape {link} failed: {e}")
            continue

    return entries


def scrape_to_feedparser_format(name: str, max_articles: int = 8) -> Optional[Dict]:
    """Return the same shape as feedparser.parse — drop-in for fetch_worker."""
    entries = scrape_blog(name, max_articles=max_articles)
    if not entries:
        return None
    # Convert to entries that each have title + link + published_parsed + content
    fp_entries = []
    for e in entries:
        try:
            pub = datetime.fromisoformat(e["published"]) if e.get("published") else datetime.now(pytz.UTC)
        except Exception:
            pub = datetime.now(pytz.UTC)
        # feedparser-stil entry
        fp_entries.append({
            "title": e["title"],
            "link": e["link"],
            "published": e.get("published"),
            "published_parsed": pub.timetuple(),
            "summary": e.get("summary", ""),
            "content": [{"value": e.get("content", "")}],
            "author": e.get("author"),
            "media_content": [{"url": e["image_url"]}] if e.get("image_url") else [],
        })
    return {
        "entries": fp_entries,
        "feed": {"title": name},
    }


def is_scrapable(name: str) -> bool:
    """Helper for fetch_worker to check whether a scraping config exists."""
    return name in SCRAPER_CONFIGS


# Hosts where scraping won't work — paywalls, JS-rendered SPAs, hard Cloudflare.
# Skip these to avoid wasted fetch + 403/empty pages.
_SCRAPE_BLOCKLIST = (
    "techcrunch.com",       # Cloudflare + paywall
    "wsj.com", "nytimes.com", "ft.com", "bloomberg.com",  # paywalls
    "youtube.com", "youtu.be",  # video, not text
    "twitter.com", "x.com",    # auth wall
    "linkedin.com",            # auth wall
    "reddit.com",              # API-only, unreliable scrape
    "news.ycombinator.com",    # don't recurse on HN itself
)


def extract_article_body(url: str, min_chars: int = 300, timeout: int = 8) -> Optional[str]:
    """Generic article-body extractor for thin-RSS fallback.

    Given an article URL (typically from an HN/Reddit/Lobste.rs link-share or a
    truncated RSS entry), fetch the page and extract the main body text.

    Returns:
        - extracted text (>= min_chars) on success
        - None on failure, blocked host, or content too short

    Strategy:
        1. Skip blocked hosts (paywall/SPA/auth-wall) — return None fast
        2. Fetch with browser User-Agent
        3. Try og:description meta + main/article body
        4. Fallback to <main>, <article>, then largest <div>
        5. Strip script/style/nav/aside before extracting text
        6. Cap at 20000 chars; require >= min_chars after extraction
    """
    if not url:
        return None
    try:
        host = urlparse(url).netloc.lower().lstrip("www.")
    except Exception:
        return None
    if any(bad in host for bad in _SCRAPE_BLOCKLIST):
        return None

    soup = _fetch(url, timeout=timeout)
    if not soup:
        return None

    # Strip non-content elements before text extraction
    for tag in soup.find_all(["script", "style", "noscript", "iframe",
                               "nav", "aside", "footer", "header", "form"]):
        tag.decompose()

    # Try semantic content elements in order of likelihood
    body = (
        soup.find("article")
        or soup.find("main")
        or soup.select_one("[role='main'], .post-content, .article-content, .entry-content")
    )

    text = ""
    if body:
        text = _extract_text(body)

    # If semantic body didn't yield enough, try og:description as supplement
    if len(text) < min_chars:
        og_desc = soup.find("meta", property="og:description")
        if og_desc and og_desc.get("content"):
            desc = og_desc["content"].strip()
            text = (desc + "\n\n" + text).strip()

    text = text[:20000]
    return text if len(text) >= min_chars else None
