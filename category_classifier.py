"""SBERT-based tech_category classification.

Uses the same sentence-transformers/all-mpnet-base-v2 model as article_merger
so we don't load another model. Builds prototype embeddings from existing
approved articles (per category) and classifies new articles via cosine similarity.

Usage:
    from category_classifier import CategoryClassifier
    cc = CategoryClassifier(sbert_model)
    cc.fit_from_db(session)  # Once — builds prototypes
    category, score = cc.classify("Claude Code blocks commits...")
    # → ('ai-dev', 0.82)
"""

from __future__ import annotations
import logging
import json
from pathlib import Path
from typing import Optional

import numpy as np

logger = logging.getLogger("category_classifier")

PROTOTYPES_PATH = Path(__file__).parent / "data" / "category_prototypes.json"

# Confidence threshold: below this → return None (let the LLM decide)
CONFIDENCE_THRESHOLD = 0.55

# Allsikt's 22 categories (besides "skip" which shouldn't be classified — it's action_signal)
# Expanded 2026-05-11 with: devops, backend, frontend, data-stack, mobile, gamedev, compliance, copy, support
# Dropped: "social" (not used elsewhere — was only in prompts.py)
TECH_CATEGORIES = [
    # Tech-stack categories
    "ai-dev", "ai-creative", "devops", "backend", "frontend",
    "data-stack", "mobile", "gamedev", "cms", "e-commerce",
    "hosting", "security", "compliance", "ux",
    # Business/role categories
    "seo", "ads", "copy", "support",
    "sales", "marketing", "consulting", "competitors",
]


class CategoryClassifier:
    """SBERT prototype classifier for tech_category."""

    def __init__(self, sbert_model):
        self.sbert = sbert_model
        self.prototypes: dict[str, np.ndarray] = {}  # category → mean embedding
        self.sample_counts: dict[str, int] = {}

    def fit_from_db(self, session, min_samples_per_category: int = 5) -> None:
        """Build prototype embeddings from approved articles in the DB.

        For each category: sample 20-50 representative titles+summaries,
        embed them, compute the mean vector as the "prototype" for the category.
        """
        from models import Article
        from sqlalchemy import func

        prototypes: dict[str, list[str]] = {}
        for cat in TECH_CATEGORIES:
            articles = (
                session.query(Article.title, Article.summary)
                .filter(
                    Article.tech_category == cat,
                    Article.approved == True,  # noqa
                    Article.action_signal != "skip",
                )
                .order_by(func.random())
                .limit(50)
                .all()
            )
            if len(articles) < min_samples_per_category:
                logger.warning(
                    f"Category '{cat}': only {len(articles)} samples — may be an unreliable prototype"
                )
            texts = []
            for title, summary in articles:
                t = (title or "")[:200]
                s = (summary or "")[:300]
                if t:
                    texts.append(f"{t}. {s}".strip())
            prototypes[cat] = texts
            self.sample_counts[cat] = len(texts)

        # Compute mean embedding per category
        for cat, texts in prototypes.items():
            if not texts:
                continue
            embeddings = self.sbert.encode(texts, normalize_embeddings=True, show_progress_bar=False)
            mean_emb = embeddings.mean(axis=0)
            # Re-normalize
            mean_emb = mean_emb / (np.linalg.norm(mean_emb) + 1e-9)
            self.prototypes[cat] = mean_emb

        logger.info(
            f"Fitted {len(self.prototypes)} prototypes from "
            f"{sum(self.sample_counts.values())} total samples"
        )

    def save(self, path: Path = PROTOTYPES_PATH) -> None:
        """Persist prototypes to disk."""
        path.parent.mkdir(parents=True, exist_ok=True)
        data = {
            cat: emb.tolist() for cat, emb in self.prototypes.items()
        }
        data["__sample_counts"] = self.sample_counts
        with open(path, "w") as f:
            json.dump(data, f)
        logger.info(f"Saved prototypes to {path}")

    def load(self, path: Path = PROTOTYPES_PATH) -> bool:
        """Load prototypes from disk. Returns True if successful."""
        if not path.exists():
            return False
        with open(path) as f:
            data = json.load(f)
        self.sample_counts = data.pop("__sample_counts", {})
        self.prototypes = {cat: np.array(emb) for cat, emb in data.items()}
        return True

    def classify(self, text: str) -> tuple[Optional[str], float]:
        """Classify text to the best tech_category.

        Returns (category, confidence) or (None, 0.0) if below threshold.
        """
        if not self.prototypes or not text:
            return None, 0.0
        embedding = self.sbert.encode([text], normalize_embeddings=True, show_progress_bar=False)[0]

        # Cosine similarity against all prototypes
        scores: dict[str, float] = {}
        for cat, proto in self.prototypes.items():
            scores[cat] = float(np.dot(embedding, proto))

        best_cat = max(scores, key=scores.get)
        best_score = scores[best_cat]

        if best_score < CONFIDENCE_THRESHOLD:
            return None, best_score

        return best_cat, best_score

    def classify_with_runners_up(self, text: str, top_k: int = 3) -> list[tuple[str, float]]:
        """Return top-k categories sorted by score."""
        if not self.prototypes or not text:
            return []
        embedding = self.sbert.encode([text], normalize_embeddings=True, show_progress_bar=False)[0]
        scores = [(cat, float(np.dot(embedding, proto))) for cat, proto in self.prototypes.items()]
        scores.sort(key=lambda x: -x[1])
        return scores[:top_k]


# ──────────────────────────────────────────────────────────────────────────
# CLI: build prototypes from DB once
# ──────────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    import argparse
    from dotenv import load_dotenv

    load_dotenv()

    parser = argparse.ArgumentParser()
    parser.add_argument("--rebuild", action="store_true", help="Build prototypes from DB")
    parser.add_argument("--test", action="store_true", help="Test classifier against smoke-cases")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")

    print("Loading SBERT model...")
    from sentence_transformers import SentenceTransformer
    sbert = SentenceTransformer("sentence-transformers/all-mpnet-base-v2", device="cpu")
    cc = CategoryClassifier(sbert)

    if args.rebuild:
        from event_injector import _get_session
        session = _get_session()
        try:
            cc.fit_from_db(session)
            cc.save()
            print(f"\n{'Category':<22}{'Samples':>10}")
            print("-" * 35)
            for cat, n in sorted(cc.sample_counts.items(), key=lambda x: -x[1]):
                print(f"{cat:<22}{n:>10}")
        finally:
            session.close()

    if args.test:
        if not cc.load():
            print("ERROR: prototypes missing, run --rebuild first")
            exit(1)

        test_cases = [
            "Anthropic ships Claude Code with new MCP integration",
            "Critical RCE-vulnerability CVE-2026-3854 in GitHub patched",
            "React Server Components vs Client Components: architecture tradeoffs",
            "How to set up a Cloudflare CDN for better performance",
            "Next.js 15 launches built-in AI content tooling",
            "Acme Agency wins a regional government contract",
            "City government opens a web-development tender",
            "ChatGPT starts showing ads in search results",
        ]
        print(f"\n{'Title':<60}{'Top-3 (cat: score)':<60}")
        print("-" * 120)
        for title in test_cases:
            top3 = cc.classify_with_runners_up(title, top_k=3)
            top3_str = " | ".join(f"{c}:{s:.2f}" for c, s in top3)
            print(f"{title[:58]:<60}{top3_str:<60}")
