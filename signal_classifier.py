"""Regex-based action_signal classification for a tech-news feed.

Deterministic pre-classifier that runs BEFORE the LLM. Catches high-confidence
signals (CVE, Claude, framework releases) that the LLM today misclassifies 25-35% of the time.

Returns None if no pattern matches — then logic falls back to
the LLM's classification or default tier based on relevance_score.

Usage:
    from signal_classifier import classify_signal
    signal = classify_signal(title="CVE-2026-3854 RCE in GitHub patched", body=...)
    # → 'urgent'
"""

from __future__ import annotations
import re
from typing import Optional

# ──────────────────────────────────────────────────────────────────────────
# Patterns
# ──────────────────────────────────────────────────────────────────────────

# URGENT — security events that require immediate action
URGENT_PATTERNS = [
    # CVE numbers (all variants)
    re.compile(r"\bCVE[- ]?\d{4}[- ]?\d{4,7}\b", re.IGNORECASE),
    # Critical security keywords
    re.compile(r"\bcritical\s+(rce|vulnerability|exploit|bug|security)\b", re.IGNORECASE),
    re.compile(r"\b(zero[- ]?day|0[- ]?day)\b", re.IGNORECASE),
    re.compile(r"\bactively\s+exploited\b", re.IGNORECASE),
    re.compile(r"\bemergency\s+patch\b", re.IGNORECASE),
    re.compile(r"\b(rce|remote\s+code\s+execution)\b", re.IGNORECASE),
    re.compile(r"\bbackdoor\b", re.IGNORECASE),
    re.compile(r"\b(authentication\s+bypass|auth\s+bypass)\b", re.IGNORECASE),
    re.compile(r"\bsupply[- ]chain\s+attack\b", re.IGNORECASE),
    # Package / dependency supply-chain compromise
    re.compile(r"\b(plugin|package|dependency|library)[- ](vulnerab|exploit|compromise)", re.IGNORECASE),
    re.compile(r"\bmalicious\s+(package|dependency|update)\b", re.IGNORECASE),
]

# CLAUDE-UPDATE — Claude/Anthropic/MCP-related
CLAUDE_PATTERNS = [
    re.compile(r"\b(claude|anthropic)\b", re.IGNORECASE),
    re.compile(r"\bclaude[- ]code\b", re.IGNORECASE),
    re.compile(r"\b(haiku|sonnet|opus)\s*\d", re.IGNORECASE),  # haiku 4.5, sonnet 4 etc
    re.compile(r"\b(MCP|Model\s+Context\s+Protocol)\b", re.IGNORECASE),
    re.compile(r"\bagent\s+sdk\b", re.IGNORECASE),
    re.compile(r"\bclaude\s+(api|max|pro)\b", re.IGNORECASE),
]

# NEXT-SPRINT — major versions / breaking changes in widely-used tools
SPRINT_PATTERNS = [
    re.compile(r"\b(react|next\.?js|vue|angular|svelte)\b", re.IGNORECASE),
    re.compile(r"\b(node(\.js)?|deno|bun)\s*\d", re.IGNORECASE),
    re.compile(r"\b(django|fastapi|flask|rails|laravel|spring)\b", re.IGNORECASE),
    re.compile(r"\b(postgres(ql)?|mysql|redis|mongodb)\s*\d", re.IGNORECASE),
    re.compile(r"\b(docker|kubernetes|terraform)\b", re.IGNORECASE),
    re.compile(r"\b(python|php|ruby|go|rust|java|typescript)\s*\d+(\.\d+)?\b", re.IGNORECASE),  # version bumps
    re.compile(r"\b(breaking\s+change|major\s+(version|release)|deprecat)", re.IGNORECASE),
]

# SKIP — obviously irrelevant
SKIP_PATTERNS = [
    # Career noise
    re.compile(r"\b(getting started|how I learned|my journey)\b", re.IGNORECASE),
    # Not tech-related
    re.compile(r"\b(marathon|odd[- ]numbered\s+drugs)\b", re.IGNORECASE),
    # Geo-irrelevant
    re.compile(r"\b(bharat votes|indian elections|medicare advantage|cms[- ]hcc)\b", re.IGNORECASE),
    # Tutorial noise (low-signal)
    re.compile(r"\b(tutorial|step[- ]by[- ]step\s+guide|how\s+to\s+(get\s+started|setup|install))\b", re.IGNORECASE),
    # Personal/blog posts
    re.compile(r"\b(my\s+experience\s+with|i\s+built\s+a|i\s+made\s+a)\b", re.IGNORECASE),
]


# ──────────────────────────────────────────────────────────────────────────
# Public API
# ──────────────────────────────────────────────────────────────────────────

def classify_signal(
    title: str,
    body: str = "",
    relevance_score: Optional[int] = None,
) -> tuple[Optional[str], Optional[str]]:
    """Classify action_signal with regex.

    Returns (signal, reason) where:
        signal: 'urgent', 'claude-update', 'next-sprint', 'skip', or None
        reason: matching that explains the choice (for audit/debug)

    None means "no high-confidence regex match — let LLM/default decide".
    """
    title = title or ""
    body = (body or "")[:1000]  # Only intro of body — enough for regex
    text = f"{title} {body}"

    # Order matters: urgent > claude > sprint > skip
    # (CVE in a Claude-related article = urgent, not claude-update)
    for pattern in URGENT_PATTERNS:
        m = pattern.search(text)
        if m:
            return "urgent", f"urgent-match: {m.group(0)[:50]}"

    for pattern in CLAUDE_PATTERNS:
        m = pattern.search(title)  # Title only for claude (otherwise too many false positives)
        if m:
            return "claude-update", f"claude-match: {m.group(0)[:50]}"

    for pattern in SPRINT_PATTERNS:
        m = pattern.search(text)
        if m:
            return "next-sprint", f"sprint-match: {m.group(0)[:50]}"

    for pattern in SKIP_PATTERNS:
        m = pattern.search(title)  # Title-only for skip
        if m:
            return "skip", f"skip-match: {m.group(0)[:50]}"

    # No regex match — use relevance if given
    if relevance_score is not None:
        if relevance_score < 4:
            return "skip", f"low-relevance ({relevance_score})"
        # Else: leave to LLM/default
    return None, "no regex match"


def is_high_confidence(signal: Optional[str]) -> bool:
    """Return True if the signal is from regex (deterministic match)."""
    return signal in {"urgent", "claude-update", "next-sprint", "skip"}


# ──────────────────────────────────────────────────────────────────────────
# Standalone test
# ──────────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    test_cases = [
        ("Critical RCE-vulnerability CVE-2026-3854 in GitHub patched", "urgent"),
        ("Apple requires the iOS 26 SDK for App Store submission", None),  # no clear match
        ("Claude Code adds a pre-commit hook for tool calls", "claude-update"),
        ("React 19 ships Server Components by default", "next-sprint"),
        ("Critical RCE found in a widely-used npm package", "urgent"),
        ("Bharat Votes: AI assistant for India's election process", "skip"),
        ("CMS-HCC Risk Adjustment for Medicare Advantage", "skip"),
        ("Anthropic Prompt Engineering Best Practices", "claude-update"),
        ("Warning: an AI agent wiped a prod DB in 9 seconds", None),  # no CVE/exploit keyword
        ("Next.js 15 released with a new caching API", "next-sprint"),
    ]
    print(f"{'Title':<70}{'Expected':<22}{'Got':<22}{'Match':>6}")
    print("-" * 120)
    correct = 0
    for title, expected in test_cases:
        got, reason = classify_signal(title)
        match = "✅" if got == expected else "❌"
        if got == expected:
            correct += 1
        print(f"{title[:68]:<70}{expected or '(none)':<22}{got or '(none)':<22}{match:>6}")
    print(f"\n{correct}/{len(test_cases)} correct")
