"""llm_error_logger.py — structured logging for LLM failures.

Persists every LLM error/parse-failure to disk so we can debug after-the-fact:
  - Article identifiers (link, source) so we can find the source RSS item
  - Model name + raw response
  - Parse error / exception trace
  - Timestamps
  - Token usage if available

Two outputs:
  1. logs/llm_errors.jsonl — append-only structured log (one JSON line per error)
  2. logs/llm_errors_human.log — human-readable for tail-watching during dev

Usage:
    from llm_error_logger import log_llm_error

    log_llm_error(
        kind="parse_failure",
        model="openai/gpt-oss-20b",
        article_link=meta['link'],
        article_source=source,
        raw_response=response_text,
        parse_error=str(e),
        prompt_tokens=resp.usage.prompt_tokens,
        completion_tokens=resp.usage.completion_tokens,
        context={"slot": idx, "batch_size": len(contents)},
    )
"""
from __future__ import annotations

import json
import logging
import os
import threading
import traceback
from datetime import datetime
from pathlib import Path
from typing import Any, Optional

import pytz

LOG_DIR = Path(__file__).parent / "logs"
JSONL_PATH = LOG_DIR / "llm_errors.jsonl"
HUMAN_PATH = LOG_DIR / "llm_errors_human.log"

# Thread-safe writes (workers run in parallel)
_LOCK = threading.Lock()

# Set up Python-logging handler (writes to llm_errors_human.log)
_logger = logging.getLogger("llm_errors")
_logger.setLevel(logging.INFO)
_logger.propagate = False  # don't bubble to root


def _ensure_log_dir():
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    if not _logger.handlers:
        handler = logging.FileHandler(HUMAN_PATH, mode='a', encoding='utf-8')
        handler.setFormatter(logging.Formatter(
            '%(asctime)s [%(levelname)s] %(message)s',
            datefmt='%Y-%m-%d %H:%M:%S'
        ))
        _logger.addHandler(handler)


def log_llm_error(
    *,
    kind: str,                              # 'parse_failure' | 'api_error' | 'validation_failure' | 'timeout'
    model: str,
    article_link: Optional[str] = None,
    article_source: Optional[str] = None,
    article_title: Optional[str] = None,
    raw_response: Optional[str] = None,
    parse_error: Optional[str] = None,
    exception: Optional[Exception] = None,
    prompt_tokens: Optional[int] = None,
    completion_tokens: Optional[int] = None,
    finish_reason: Optional[str] = None,
    context: Optional[dict[str, Any]] = None,
) -> None:
    """Persist one LLM failure to disk. Never raises.

    Cap raw_response at 8000 chars to avoid runaway logs."""
    try:
        _ensure_log_dir()

        # Cap raw response to keep log files reasonable
        capped_response = (raw_response or "")[:8000]
        truncated = bool(raw_response and len(raw_response) > 8000)

        entry = {
            "ts": datetime.now(pytz.UTC).isoformat(),
            "kind": kind,
            "model": model,
            "article": {
                "link": article_link,
                "source": article_source,
                "title": (article_title or "")[:200],
            },
            "raw_response": capped_response,
            "raw_response_truncated": truncated,
            "parse_error": parse_error,
            "exception_type": type(exception).__name__ if exception else None,
            "exception_msg": str(exception) if exception else None,
            "exception_trace": traceback.format_exc() if exception else None,
            "tokens": {
                "prompt": prompt_tokens,
                "completion": completion_tokens,
            },
            "finish_reason": finish_reason,
            "context": context or {},
        }

        with _LOCK:
            # JSON-line for machine-readable analysis
            with open(JSONL_PATH, "a", encoding="utf-8") as f:
                f.write(json.dumps(entry, ensure_ascii=False) + "\n")

            # Human-readable
            human_msg = (
                f"[{kind}] model={model} src={article_source!r} link={article_link!r}\n"
                f"  title: {(article_title or '')[:120]}\n"
                f"  parse_error: {parse_error}\n"
                f"  exception:   {entry['exception_type']}: {entry['exception_msg']}\n"
                f"  tokens: in={prompt_tokens}, out={completion_tokens}, finish={finish_reason}\n"
                f"  raw response (first 500 chars):\n    {capped_response[:500].replace(chr(10), chr(10) + '    ')}\n"
                f"  ----------------------------------------"
            )
            _logger.error(human_msg)
    except Exception as ex:
        # Last-resort fallback so logging-failures don't break the pipeline
        try:
            print(f"⚠️  log_llm_error itself failed: {type(ex).__name__}: {ex}")
        except Exception:
            pass


def recent_errors(n: int = 20) -> list[dict]:
    """Read the last N errors from the JSONL log. For CLI/debugging."""
    if not JSONL_PATH.exists():
        return []
    out = []
    with open(JSONL_PATH, "r", encoding="utf-8") as f:
        for line in f:
            try:
                out.append(json.loads(line))
            except Exception:
                continue
    return out[-n:]


if __name__ == "__main__":
    # CLI: tail the most recent errors
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=10)
    ap.add_argument("--kind", help="Filter by kind")
    args = ap.parse_args()
    errs = recent_errors(args.n * 4)  # over-fetch then filter
    if args.kind:
        errs = [e for e in errs if e.get("kind") == args.kind]
    errs = errs[-args.n:]
    for e in errs:
        print(f"\n[{e['ts']}] {e['kind']} {e['model']}")
        print(f"  link:  {e['article']['link']}")
        print(f"  title: {e['article']['title']}")
        print(f"  parse_error: {e.get('parse_error')}")
        print(f"  exception:   {e.get('exception_type')}: {e.get('exception_msg')}")
        if e.get("raw_response"):
            print(f"  raw (first 200): {e['raw_response'][:200]}")
