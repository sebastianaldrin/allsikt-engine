"""
Local SBERT embedding microservice (default port 8010, set SBERT_PORT).
Exposes the /health and /embed contract that core/embedding.py expects.

Usage:
    python sbert_service.py
"""
import os
# Limit PyTorch/OMP thread spawning before torch is imported (via SentenceTransformer).
# Default is os.cpu_count() = 16 threads/encode on a 16-core laptop. With 4 workers
# calling in parallel = 64+ threads = memory bloat and leak over time.
os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("MKL_NUM_THREADS", "2")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "2")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import logging
from flask import Flask, request, jsonify
from sentence_transformers import SentenceTransformer
import torch
torch.set_num_threads(2)

logging.basicConfig(level=logging.INFO)
log = logging.getLogger("sbert")

MODEL_NAME = os.environ.get("SBERT_MODEL", "sentence-transformers/all-mpnet-base-v2")
DEVICE = os.environ.get("SBERT_DEVICE", "cpu")

log.info("Loading SBERT model %s on %s ...", MODEL_NAME, DEVICE)
model = SentenceTransformer(MODEL_NAME, device=DEVICE)
log.info("Model loaded.")

app = Flask(__name__)


@app.get("/health")
def health():
    return jsonify({"status": "ok", "model": MODEL_NAME, "device": DEVICE})


@app.post("/embed")
def embed():
    payload = request.get_json(force=True, silent=True) or {}
    texts = payload.get("texts") or []
    if not isinstance(texts, list):
        return jsonify({"error": "'texts' must be a list"}), 400
    embeddings = model.encode(
        texts,
        convert_to_numpy=True,
        show_progress_bar=False,
        normalize_embeddings=True,
    ).tolist()
    return jsonify({"embeddings": embeddings})


@app.post("/embed/direct")
def embed_direct():
    return embed()


if __name__ == "__main__":
    # Bind to localhost by default — internal microservice. Override via
    # SBERT_HOST env-var when deploying behind a load balancer.
    host = os.environ.get("SBERT_HOST", "127.0.0.1")
    port = int(os.environ.get("SBERT_PORT", 8010))
    app.run(host=host, port=port)
