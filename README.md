# Allsikt Engine

A self-hostable pipeline that turns a list of feeds into a clustered, scored,
deduplicated news feed.

You give it RSS/HTML sources. It fetches them, groups articles that cover the
same story (so five outlets reporting one event become one item), scores each
story with an LLM, tags it with a category and an action signal, and serves the
result over a small JSON API.

It can also compare *how* sources framed a story — vendor vs. independent
coverage by default ("is this the vendor's spin or independent reporting?"), or
left/center/right if you're doing media bias. That's optional and configurable.

It works with any OpenAI-compatible LLM endpoint — Together, OpenAI, Groq, a
local Ollama, vLLM. Set one base URL.

## Pipeline

```
feeds (RSS/HTML)
   │
   ▼
 FETCH ─────────▶ PRE-LLM DEDUP ─────▶ LLM EXTRACT ─────▶ EMBED + GROUP ─────▶ CLASSIFY ─────▶ MERGE ─────▶ API
 feedparser      SBERT match vs       structured JSON    SBERT + TF-IDF +     regex signal    Union-Find    /feed
 + HTML scrape   last 24h (skip       per article        entity overlap       + SBERT cat     clusters +    /article
                 LLM if duplicate)                       clustering           + LLM score     LLM arbiter   /search
```

1. **Fetch** — a scheduler enqueues fetch jobs; workers pull RSS via `feedparser`, falling back to a BeautifulSoup scraper for sites without a feed.
2. **Pre-LLM dedup** — before spending an LLM call, the engine SBERT-matches the new article against the last 24h. If another source already covered the same story (cosine ≥ 0.78), it inherits that classification and skips the model. This is where most of the LLM cost savings come from.
3. **LLM extract** — unmatched articles go to the model in batches and come back as structured JSON: title, summary, tags, category, action signal, relevance score.
4. **Embed + group** — SBERT embeddings plus a hybrid score (0.7 SBERT + 0.3 TF-IDF, with entity overlap) decide whether an article joins an existing cluster. Thresholds tighten for larger and older clusters.
5. **Classify + score** — a regex pass catches high-confidence signals (a CVE is `urgent`), an SBERT prototype classifier assigns a category, and an optional LLM scorer rates the story across seven dimensions.
6. **Merge** — every few minutes, Union-Find re-clusters recent stories. The LLM arbiter only runs on the uncertain pairs (score 0.50–0.82), capped per cycle. Approved articles keep their id/url/slug so links stay stable.
7. **Serve** — a small Flask API returns the ranked feed.

## Quick start

```bash
cp .env.example .env          # add LLM_API_KEY, or point LLM_BASE_URL at a local Ollama
docker compose up             # Postgres + Redis + Chroma + the pipeline
```

`start_system.py` is the supervisor — it starts Chroma, the SBERT service,
Redis, the fetch/process workers, the aggregator, the merger, and the API in
order. Add your feeds in `sources.py`.

Without Docker:

```bash
python -m venv venv && source venv/bin/activate
pip install -r requirements.txt
python start_system.py
```

## Configuration

Everything is environment-driven — see `.env.example`. The ones you'll touch:

| Variable | Purpose |
|---|---|
| `LLM_API_KEY`, `LLM_BASE_URL`, `LLM_MODEL` | The model endpoint |
| `DATABASE_URL` | PostgreSQL |
| `REDIS_URL` | Redis (job queue) |
| `SBERT_BASE_URL` | Embedding service |
| `VECTOR_STORE_TYPE` | `chroma` or `pinecone` |
| `ENGINE_PERSONA` | Who you're curating for — gets injected into the LLM prompts |
| `PRE_LLM_CLUSTER_ENABLED` | Skip the LLM for duplicate stories |
| `PERSPECTIVE_COMPARISON_ENABLED` / `PERSPECTIVE_AXIS` | Compare framing across sources (`commercial` or `political`) |

Feeds live in `sources.py`. Similarity thresholds and queue limits are in
`constants.py`.

## Layout

```
start_system.py        process supervisor
news_aggregator.py     fetch scheduler
fetch_worker.py        RSS/HTML fetch workers
tasks.py               fetch + LLM extraction
worker.py              per-article processing
article_grouping.py    clustering + summary generation
article_merger.py      post-hoc Union-Find merge + arbiter
ai_news_scorer.py      LLM quality scoring
signal_classifier.py   regex action-signal classifier
category_classifier.py SBERT prototype category classifier
perspective.py         optional vendor/independent (or left/right) framing comparison
sbert_service.py       embedding microservice
core/                  vector store, RAG, locks, entity extraction
utils/ner_api.py       entity-recognition microservice
models.py              SQLAlchemy schema
app.py                 read API
```

## License

[AGPL-3.0](LICENSE). Self-host, fork, and modify freely. If you run a modified
version as a network service, the AGPL requires you to publish your changes.
For a commercial license without that requirement, contact the maintainer.

The engine is the open part. The hosted product built on it (customer-stack
mapping, billing, the UI) is separate and not in this repo.
