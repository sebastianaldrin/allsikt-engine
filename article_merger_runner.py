"""
article_merger_runner.py — scheduled runner for article_merger.

Runs as its own process. Takes no arguments — configured via env:
  MERGE_INTERVAL_SECONDS=180          # 3 min default
  MERGE_DRY_RUN=0                     # 1 = only log, don't merge
  MERGE_LOCK_KEY=allsikt:merge:lock   # Redis lock so only one instance runs
  MERGE_LOCK_TTL=240                  # Lock TTL > interval (safety)

Uses Redis distributed lock — if someone is already running the cycle, skip this round.
"""
from __future__ import annotations

import os
# Limit PyTorch/numpy thread spawning to 2 per process. Default is
# os.cpu_count() which spawns 16+ threads on a typical laptop. With multiple
# workers + sbert + merger this becomes 50-100+ threads total = memory bloat.
os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("MKL_NUM_THREADS", "2")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "2")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import time
import signal
import logging
import sys

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s [%(levelname)s] %(name)s: %(message)s',
)
logger = logging.getLogger("merger.runner")

INTERVAL = int(os.getenv("MERGE_INTERVAL_SECONDS", "180"))
DRY_RUN = os.getenv("MERGE_DRY_RUN", "0") == "1"
LOCK_KEY = os.getenv("MERGE_LOCK_KEY", "allsikt:merge:lock")
LOCK_TTL = int(os.getenv("MERGE_LOCK_TTL", "240"))


_running = True


def _shutdown(signum, frame):
    global _running
    logger.info(f"received signal {signum}, shutting down after current cycle")
    _running = False


signal.signal(signal.SIGINT, _shutdown)
signal.signal(signal.SIGTERM, _shutdown)


class _HTTPSBERTAdapter:
    """Drop-in for SentenceTransformer that calls sbert_service over HTTP.

    Why: loading the model in-process duplicates ~2GB of RAM (sbert_service
    already has it loaded at port 8010). This adapter sends batches over
    HTTP instead. Only .encode() is implemented since that's all
    article_merger uses. Returns numpy.ndarray to match the original API.
    """
    def __init__(self, base_url="http://localhost:8010", batch_size=64):
        import requests
        self._req = requests
        self.base_url = base_url.rstrip('/')
        self.batch_size = batch_size

    def encode(self, texts, normalize_embeddings=True, show_progress_bar=False, **kwargs):
        import numpy as np
        if isinstance(texts, str):
            texts = [texts]
        all_embeddings = []
        for i in range(0, len(texts), self.batch_size):
            batch = [t[:8000] if t and len(t) > 8000 else (t or "") for t in texts[i:i+self.batch_size]]
            r = self._req.post(f"{self.base_url}/embed", json={"texts": batch}, timeout=60)
            r.raise_for_status()
            embeddings = r.json().get("embeddings", [])
            all_embeddings.extend(embeddings)
        arr = np.array(all_embeddings, dtype=np.float32)
        if normalize_embeddings and arr.size:
            norms = np.linalg.norm(arr, axis=1, keepdims=True)
            norms = np.where(norms > 0, norms, 1.0)
            arr = arr / norms
        return arr


def _make_resources():
    """Lazy-init expensive resources once per process."""
    from sqlalchemy import create_engine
    from sqlalchemy.orm import sessionmaker
    from llm_client import make_client
    from config import config
    from redis import Redis

    logger.info("Connecting to sbert_service via HTTP (saves ~2GB vs in-process model)...")
    sbert = _HTTPSBERTAdapter(base_url=os.getenv("SBERT_URL", "http://localhost:8010"))

    logger.info("Connecting to Postgres...")
    engine = create_engine(config.SQLALCHEMY_DATABASE_URI, pool_pre_ping=True)
    Session = sessionmaker(bind=engine)

    logger.info(f"Initialising LLM client (arbiter model: {os.getenv('MERGE_ARBITER_MODEL', 'openai/gpt-oss-120b')})...")
    llm = make_client()

    logger.info("Connecting to Redis (for distributed lock)...")
    redis_conn = Redis(host=os.getenv('REDIS_HOST', 'localhost'), port=int(os.getenv('REDIS_PORT', '6379')), decode_responses=True)

    return sbert, Session, llm, redis_conn


def _try_acquire_lock(redis_conn) -> bool:
    """SET NX EX for distributed lock. Returns True if we own the lock."""
    try:
        return redis_conn.set(LOCK_KEY, str(os.getpid()), nx=True, ex=LOCK_TTL) is True
    except Exception as e:
        logger.warning(f"Lock acquisition failed: {e}")
        return False


# Atomic compare-and-delete via Lua script (registered once).
# Prevents race between GET and DELETE where lock TTL expires between commands
# and another process grabs the lock. Lua runs atomically on the Redis server.
_RELEASE_LOCK_SCRIPT = """
if redis.call("get", KEYS[1]) == ARGV[1] then
    return redis.call("del", KEYS[1])
else
    return 0
end
"""

_release_script = None


def _release_lock(redis_conn):
    global _release_script
    try:
        own_pid = str(os.getpid())
        if _release_script is None:
            _release_script = redis_conn.register_script(_RELEASE_LOCK_SCRIPT)
        # Atomic on Redis server side
        _release_script(keys=[LOCK_KEY], args=[own_pid])
    except Exception as e:
        logger.warning(f"Lock release failed: {e}")


def main():
    global _running
    logger.info("=" * 60)
    logger.info(f"article_merger_runner starting")
    logger.info(f"  interval: {INTERVAL}s   dry_run: {DRY_RUN}")
    logger.info(f"  arbiter_model: {os.getenv('MERGE_ARBITER_MODEL', 'openai/gpt-oss-120b')}")
    logger.info(f"  llm_lower: {os.getenv('MERGE_LLM_LOWER', '0.50')}")
    logger.info(f"  auto_threshold: {os.getenv('MERGE_AUTO_THRESHOLD', '0.78')}")
    logger.info("=" * 60)

    try:
        sbert, Session, llm, redis_conn = _make_resources()
    except Exception as e:
        logger.exception("Failed to initialise resources, exiting")
        sys.exit(1)

    from article_merger import run_merge_cycle, auto_approve_eligible_articles

    # Startup sweep: auto-approve immediately without waiting for the first cycle.
    # Fast + safe — no LLM or SBERT needed, just a DB query.
    # This makes already qualified pending articles get published right
    # after restart, instead of waiting 3 minutes for the first merge cycle.
    if not DRY_RUN:
        try:
            session = Session()
            try:
                approved = auto_approve_eligible_articles(session)
                if approved > 0:
                    logger.info(f"Startup auto-approve sweep: {approved} articles published")
                else:
                    logger.info("Startup auto-approve sweep: 0 candidates")
            finally:
                session.close()
        except Exception as e:
            logger.exception("Startup auto-approve sweep failed (non-critical)")

    # Initial 30s delay so Flask/workers can start first on a full system restart
    initial_delay = int(os.getenv("MERGE_INITIAL_DELAY", "30"))
    logger.info(f"Initial delay {initial_delay}s before first merge cycle")
    for _ in range(initial_delay):
        if not _running:
            return
        time.sleep(1)

    import gc
    while _running:
        cycle_start = time.time()

        if not _try_acquire_lock(redis_conn):
            logger.info("Another merger instance is running — skipping this cycle")
        else:
            session = Session()
            try:
                summary = run_merge_cycle(session, sbert, llm, dry_run=DRY_RUN)
                logger.info(f"cycle complete: {summary}")
            except Exception as e:
                logger.exception("Cycle crashed (unhandled)")
                try:
                    session.rollback()
                except Exception:
                    pass
            finally:
                # Detach all loaded objects so SQLAlchemy releases them.
                # Otherwise the identity-map keeps refs to 700+ Article objects
                # across cycles → 100-300 MB leak per cycle.
                try:
                    session.expire_all()
                except Exception:
                    pass
                session.close()
                _release_lock(redis_conn)
                # Force GC — numpy similarity matrices (700×700 float32 = 2 MB
                # each, two of them per cycle) and Article object graphs
                # otherwise linger until Python's generational GC catches up.
                # Explicit collect runs in <100ms and prevents per-cycle drift.
                gc.collect()

        # Wait until next cycle, but check shutdown flag every second
        elapsed = time.time() - cycle_start
        wait = max(0, INTERVAL - elapsed)
        for _ in range(int(wait)):
            if not _running:
                break
            time.sleep(1)

    logger.info("article_merger_runner shut down cleanly")


if __name__ == "__main__":
    main()
