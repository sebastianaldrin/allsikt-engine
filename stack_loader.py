"""stack_loader.py — read stack.yaml + auto-aggregate from customers.json.

Cached in-process — workers read once at spawn. To reload:
edit the file and restart workers.

Usage:
    from stack_loader import get_stack_config
    cfg = get_stack_config()
    cfg.stack_terms       # set of lowercase terms
    cfg.skip_terms
    cfg.watch_terms
    cfg.customer_terms     # auto-aggregated from customer data
    cfg.weights['stack_match']
    cfg.match_in_text(text) → dict with matches per category
"""
from __future__ import annotations
import json
import logging
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Set

import yaml

logger = logging.getLogger(__name__)

CONFIG_PATH = Path(__file__).parent / "config" / "stack.yaml"
CUSTOMERS_PATH = Path(__file__).parent / "customers.json"


@dataclass
class StackConfig:
    stack_terms: Set[str] = field(default_factory=set)
    watch_terms: Set[str] = field(default_factory=set)
    skip_terms: Set[str] = field(default_factory=set)
    customer_terms: Dict[str, int] = field(default_factory=dict)  # term → customer count
    weights: Dict[str, float] = field(default_factory=dict)

    def match_in_text(self, text: str) -> dict:
        """Count matches per category in text. Lowercase substring check."""
        if not text:
            return {"stack": 0, "watch": 0, "skip": 0, "customer": 0}
        t = text.lower()
        stack_hits = sum(1 for term in self.stack_terms if term in t)
        watch_hits = sum(1 for term in self.watch_terms if term in t)
        skip_hits = sum(1 for term in self.skip_terms if term in t)
        # Customer: weighted by number of customers per term
        customer_score = 0
        for term, n_customers in self.customer_terms.items():
            if term in t:
                customer_score += n_customers
        return {
            "stack": stack_hits,
            "watch": watch_hits,
            "skip": skip_hits,
            "customer": customer_score,
        }

    def stack_modifier(self, text: str, fetched_hours_ago: float = 999) -> dict:
        """Return score modifier based on stack overlap.

        Returns:
          {
            'modifier': float,  # net contribution to add to the score
            'auto_skip': bool,  # if True → auto-skip the article
            'reasons': [str],   # debuggable reasons
          }
        """
        m = self.match_in_text(text)
        reasons = []
        modifier = 0.0
        auto_skip = False

        if m['skip'] > 0:
            # Soft skip — lowers score, sinks to bottom of sort but not removed
            modifier += self.weights.get('skip_list_match', -0.5)
            reasons.append(f"skip-list ({m['skip']} match)")
            # auto_skip=False because user wants a "soft" filter, not hard-exclude
            # To enable hard-skip: set auto_skip = m['skip'] >= 2 or similar

        if m['stack'] > 0:
            cap = min(m['stack'], 5)
            modifier += cap * self.weights.get('stack_match', 0.05)
            reasons.append(f"stack ({m['stack']} match)")

        if m['customer'] > 0:
            cap = min(m['customer'], 10)
            modifier += cap * self.weights.get('customer_match', 0.03)
            reasons.append(f"customer-stack ({m['customer']} weighted)")

        if m['watch'] > 0:
            modifier += self.weights.get('watch_list_match', 0.10)
            reasons.append(f"watch-list ({m['watch']} match)")

        if fetched_hours_ago < 24:
            modifier += self.weights.get('freshness_24h', 0.10)
            reasons.append("fresh <24h")
        elif fetched_hours_ago < 168:
            modifier += self.weights.get('freshness_7d', 0.05)
            reasons.append("fresh <7d")

        return {'modifier': modifier, 'auto_skip': False, 'reasons': reasons,
                'matches': m}


_cached_config: StackConfig | None = None


def _flatten_terms(d: dict) -> Set[str]:
    """Flatten a nested dict → set of lowercase strings."""
    out = set()
    if isinstance(d, dict):
        for v in d.values():
            out |= _flatten_terms(v)
    elif isinstance(d, list):
        for item in d:
            if isinstance(item, str):
                out.add(item.lower().strip())
            else:
                out |= _flatten_terms(item)
    elif isinstance(d, str):
        out.add(d.lower().strip())
    return out


def _aggregate_customer_stack() -> Dict[str, int]:
    """Count customer stack tags from customers.json. Returns
    {term: n_customers}."""
    if not CUSTOMERS_PATH.exists():
        return {}
    try:
        customers = json.loads(CUSTOMERS_PATH.read_text())
    except Exception as e:
        logger.warning(f"Could not read {CUSTOMERS_PATH}: {e}")
        return {}
    counter = Counter()
    for c in customers:
        for tag in c.get('stack', []):
            counter[tag.lower().strip()] += 1
        # Plugins are counted too (add as lowercase)
        for plugin in c.get('plugins', []):
            counter[plugin.lower().strip()] += 1
    # Keep only terms with >= 2 customers for signal strength
    return {t: n for t, n in counter.items() if n >= 2 and len(t) > 3}


def get_stack_config(force_reload: bool = False) -> StackConfig:
    """Load stack.yaml + customer aggregate, cache in process."""
    global _cached_config
    if _cached_config is not None and not force_reload:
        return _cached_config

    cfg = StackConfig()
    if not CONFIG_PATH.exists():
        logger.warning(f"Did not find {CONFIG_PATH} — running with empty stack config")
        _cached_config = cfg
        return cfg

    try:
        data = yaml.safe_load(CONFIG_PATH.read_text())
    except Exception as e:
        logger.error(f"Could not parse {CONFIG_PATH}: {e}")
        _cached_config = cfg
        return cfg

    cfg.stack_terms = _flatten_terms(data.get('primary_stack', {}))
    cfg.watch_terms = _flatten_terms(data.get('watch_list', []))
    cfg.skip_terms = _flatten_terms(data.get('skip_list', []))
    cfg.weights = data.get('relevance_weights', {})
    cfg.customer_terms = _aggregate_customer_stack()

    logger.info(
        f"StackConfig loaded: {len(cfg.stack_terms)} stack / "
        f"{len(cfg.watch_terms)} watch / {len(cfg.skip_terms)} skip / "
        f"{len(cfg.customer_terms)} customer-aggregate"
    )
    _cached_config = cfg
    return cfg
