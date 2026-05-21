"""
LLM client factory for Allsikt — points at whatever LLM_BACKEND specifies.

Default: OpenAI-compatible client targeting LLM_BASE_URL (Together AI / Ollama / etc.).

Backend selection via LLM_BACKEND env-var:
- LLM_BACKEND=together (default) → OpenAI-compatible client (Together AI / Ollama)
- LLM_BACKEND=claude_sdk → Claude Agent SDK via local Max subscription
                            (DOGFOOD ONLY — not for paying customers)

Env-vars for 'together' backend:
- LLM_BASE_URL — OpenAI-compatible base (default http://localhost:11434/v1)
- LLM_API_KEY  — auth token
- LLM_MODEL    — model name (default qwen2.5:3b, normally Gemma 4 31B-it)

Env-vars for 'claude_sdk' backend:
- LLM_MODEL — Claude model (default claude-haiku-4-5-20251001)

Switching between backends is 1 env-var. To completely remove Claude SDK:
1. Delete llm_claude_sdk.py
2. Remove imports + 4 lines in this file (marked with # CLAUDE_SDK_*)
"""
from __future__ import annotations
import os
from openai import OpenAI


def make_client(api_key: str | None = None):
    """Return an OpenAI-compatible client targeted at LLM_BACKEND.

    The api_key argument is accepted for backwards compatibility with
    `Together(api_key=...)` callsites; it overrides LLM_API_KEY when
    provided. For local Ollama any string works.
    Ignored for claude_sdk backend (uses Claude Code subscription auth).
    """
    backend = os.getenv("LLM_BACKEND", "together").lower()

    # CLAUDE_SDK_BLOCK_START — remove this block to retire the Claude SDK
    if backend == "claude_sdk":
        from llm_claude_sdk import make_claude_client
        return make_claude_client()
    # CLAUDE_SDK_BLOCK_END

    base_url = os.getenv("LLM_BASE_URL", "http://localhost:11434/v1")
    key = api_key or os.getenv("LLM_API_KEY") or "ollama"
    return OpenAI(base_url=base_url, api_key=key)


def llm_model() -> str:
    """The default model for chat completions, env-driven."""
    backend = os.getenv("LLM_BACKEND", "together").lower()
    if backend == "claude_sdk":
        return os.getenv("LLM_MODEL", "claude-haiku-4-5-20251001")
    return os.getenv("LLM_MODEL", "qwen2.5:3b")


# Reasoning-mode models (Gemma 4 reasoning, DeepSeek-R1, Qwen-QwQ etc.)
# emit `<think>...</think>` (or `<thinking>...</thinking>`) before the answer.
# Our JSON parser and text parsers want CLEAN output. Strip defensively
# before the response is used.
import re as _re
_THINK_PATTERN = _re.compile(
    r"<think(?:ing)?>[\s\S]*?</think(?:ing)?>",
    _re.IGNORECASE,
)


def strip_reasoning(text: str | None) -> str:
    """Remove <think>...</think> blocks from LLM output.

    Model families that return reasoning blocks: Gemma 4 reasoning-mode,
    DeepSeek-R1, Qwen-QwQ. The strip is a no-op if no tag is present.
    Handles both well-formed and truncated tags.
    """
    if not text:
        return text or ""
    cleaned = _THINK_PATTERN.sub("", text)
    # Handle incomplete open-tag (if the response was truncated mid-thinking)
    if "<think" in cleaned.lower() and "</think" not in cleaned.lower():
        # Drop everything after <think since that is reasoning without closing tag
        idx = cleaned.lower().find("<think")
        cleaned = cleaned[:idx]
    return cleaned.strip()
