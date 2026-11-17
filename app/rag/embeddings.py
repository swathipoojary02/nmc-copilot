"""Embeddings: Amazon Titan Text Embeddings v2 on Bedrock, with an offline
hashing embedder so tests/CI never need AWS credentials."""
from __future__ import annotations

import hashlib
import json

import numpy as np

from app.config import settings
from app.rag.bm25 import tokenize


class HashingEmbedder:
    """Deterministic bag-of-words hashing trick (+ char trigrams). NOT semantic —
    a stand-in so the pipeline is testable offline."""

    def __init__(self, dim: int = 512):
        self.dim = dim

    def _features(self, text: str) -> list[str]:
        toks = tokenize(text)
        grams = [t[i:i + 3] for t in toks for i in range(max(len(t) - 2, 1))]
        return toks + grams

    def embed(self, texts: list[str]) -> np.ndarray:
        out = np.zeros((len(texts), self.dim), dtype=np.float32)
        for r, text in enumerate(texts):
            for f in self._features(text):
                h = int(hashlib.md5(f.encode()).hexdigest(), 16)
                out[r, h % self.dim] += 1.0 if (h >> 8) & 1 else -1.0
        norms = np.linalg.norm(out, axis=1, keepdims=True)
        return out / np.where(norms == 0, 1, norms)


class TitanEmbedder:
    def __init__(self, model_id: str | None = None, dim: int = 1024):
        import boto3
        self.client = boto3.client("bedrock-runtime", region_name=settings.aws_region)
        self.model_id = model_id or settings.embed_model_id
        self.dim = dim

    def embed(self, texts: list[str]) -> np.ndarray:
        vecs = []
        for t in texts:  # Titan v2 takes one input per call; batch via Bedrock batch inference for bulk loads
            body = json.dumps({"inputText": t, "dimensions": self.dim, "normalize": True})
            resp = self.client.invoke_model(modelId=self.model_id, body=body)
            vecs.append(json.loads(resp["body"].read())["embedding"])
        return np.asarray(vecs, dtype=np.float32)


def get_embedder():
    return TitanEmbedder() if settings.llm_provider == "bedrock" else HashingEmbedder()
