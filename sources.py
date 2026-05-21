"""Feed sources for Allsikt Engine.

This is a STARTER SET — replace it with the feeds your audience cares about.
The engine handles any RSS/Atom feed; for sites without RSS, add a config in
html_scraper.py and the fetch pipeline will scrape them.

Three exports:
  rss_feeds         {display_name: feed_url}
  SOURCE_CATEGORIES {display_name: default_category}   # default category per source
  CATEGORIES        [str]                              # the full category taxonomy
"""

# ─────────────────────────────────────────────────────────────────────
# Example feeds — a small, broad starter set. Swap in your own.
# ─────────────────────────────────────────────────────────────────────
rss_feeds = {
    # AI / ML
    "OpenAI Blog":            "https://openai.com/news/rss.xml",
    "Hugging Face Blog":      "https://huggingface.co/blog/feed.xml",
    "Simon Willison":         "https://simonwillison.net/atom/everything/",
    "Anthropic SDK (Python)": "https://github.com/anthropics/anthropic-sdk-python/releases.atom",

    # Security
    "Krebs on Security":      "https://krebsonsecurity.com/feed/",
    "The Hacker News":        "https://feeds.feedburner.com/TheHackersNews",
    "Bleeping Computer":      "https://www.bleepingcomputer.com/feed/",

    # Backend / infra / devops
    "Cloudflare Blog":        "https://blog.cloudflare.com/rss/",
    "Fly.io Blog":            "https://fly.io/blog/feed.xml",
    "Let's Encrypt":          "https://letsencrypt.org/feed.xml",

    # Frontend / web platform
    "Vercel Blog":            "https://vercel.com/atom",

    # Community / aggregators
    "Hacker News (front page)": "https://hnrss.org/frontpage",
    "Lobsters":               "https://lobste.rs/rss",

    # Releases worth tracking (GitHub Atom)
    "Node.js Releases":       "https://github.com/nodejs/node/releases.atom",
}

# Default category per source (the LLM can override per-article).
# Any source not listed defaults to "other".
SOURCE_CATEGORIES = {
    "OpenAI Blog":              "ai-dev",
    "Hugging Face Blog":        "ai-dev",
    "Simon Willison":           "ai-dev",
    "Anthropic SDK (Python)":   "ai-dev",
    "Krebs on Security":        "security",
    "The Hacker News":          "security",
    "Bleeping Computer":        "security",
    "Cloudflare Blog":          "hosting",
    "Fly.io Blog":              "devops",
    "Let's Encrypt":            "security",
    "Vercel Blog":              "frontend",
    "Hacker News (front page)": "other",
    "Lobsters":                 "other",
    "Node.js Releases":         "backend",
}

# The category taxonomy. Edit to match your audience; keep "other" as a fallback.
CATEGORIES = [
    "ai-dev",
    "ai-creative",
    "devops",
    "backend",
    "frontend",
    "data-stack",
    "mobile",
    "gamedev",
    "security",
    "hosting",
    "e-commerce",
    "compliance",
    "ux",
    "seo",
    "ads",
    "cms",
    "other",
]
