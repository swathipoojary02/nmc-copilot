"""One interface, four vector DBs: in-memory (tests), Chroma, Qdrant, pgvector.

Interview angle - when to pick which:
  * Chroma   : embedded/dev, zero-ops, prototypes.
  * Qdrant   : dedicated vector DB, rich payload filters, HNSW + quantisation, scales out.
  * pgvector : you already run Postgres -> vectors live next to relational data (joins,
               transactions, one backup story). HNSW / IVFFlat indexes.
Filters here are simple equality on scalar metadata keys (e.g. doc_type, product_line).
"""
from __future__ import annotations

import json
import uuid
from dataclasses import dataclass
from typing import Protocol

import numpy as np

from app.config import settings
from app.rag.chunking import Chunk


@dataclass
class Hit:
    chunk: Chunk
    score: float


def _matches(meta: dict, flt: dict | None) -> bool:
    if not flt:
        return True
    for k, v in flt.items():
        mv = meta.get(k)
        if isinstance(mv, list):
            if v not in mv:
                return False
        elif mv != v:
            return False
    return True


def _scalar_meta(meta: dict) -> dict:
    return {k: (",".join(v) if isinstance(v, list) else v) for k, v in meta.items()}


class VectorStore(Protocol):
    def add(self, chunks: list[Chunk], vectors: np.ndarray) -> None: ...
    def search(self, vector: np.ndarray, k: int = 10, flt: dict | None = None) -> list[Hit]: ...


class InMemoryStore:
    def __init__(self) -> None:
        self.chunks: list[Chunk] = []
        self.matrix: np.ndarray | None = None

    def add(self, chunks: list[Chunk], vectors: np.ndarray) -> None:
        self.chunks.extend(chunks)
        self.matrix = vectors if self.matrix is None else np.vstack([self.matrix, vectors])

    def search(self, vector: np.ndarray, k: int = 10, flt: dict | None = None) -> list[Hit]:
        if self.matrix is None:
            return []
        sims = self.matrix @ vector  # vectors are L2-normalised -> cosine
        order = np.argsort(-sims)
        hits = [Hit(self.chunks[i], float(sims[i])) for i in order if _matches(self.chunks[i].metadata, flt)]
        return hits[:k]


class ChromaStore:
    def __init__(self, collection: str = "ups_docs"):
        import chromadb
        self.col = chromadb.PersistentClient(path=settings.chroma_path).get_or_create_collection(
            collection, metadata={"hnsw:space": "cosine"})

    def add(self, chunks: list[Chunk], vectors: np.ndarray) -> None:
        self.col.upsert(ids=[c.chunk_id for c in chunks], embeddings=vectors.tolist(),
                        documents=[c.text for c in chunks],
                        metadatas=[{**_scalar_meta(c.metadata), "source": c.source} for c in chunks])

    def search(self, vector: np.ndarray, k: int = 10, flt: dict | None = None) -> list[Hit]:
        r = self.col.query(query_embeddings=[vector.tolist()], n_results=k, where=flt or None)
        return [Hit(Chunk(doc, meta["source"], cid, meta), 1 - dist)
                for cid, doc, meta, dist in zip(r["ids"][0], r["documents"][0], r["metadatas"][0], r["distances"][0], strict=True)]


class QdrantStore:
    def __init__(self, collection: str = "ups_docs", dim: int | None = None):
        from qdrant_client import QdrantClient
        self.client, self.collection, self.dim = QdrantClient(url=settings.qdrant_url), collection, dim

    def _ensure(self, dim: int) -> None:
        from qdrant_client import models
        if not self.client.collection_exists(self.collection):
            self.client.create_collection(self.collection, vectors_config=models.VectorParams(
                size=dim, distance=models.Distance.COSINE))

    def add(self, chunks: list[Chunk], vectors: np.ndarray) -> None:
        from qdrant_client import models
        self._ensure(vectors.shape[1])
        self.client.upsert(self.collection, points=[
            models.PointStruct(id=str(uuid.uuid5(uuid.NAMESPACE_URL, c.chunk_id)), vector=v.tolist(),
                               payload={"text": c.text, "source": c.source, "chunk_id": c.chunk_id, **c.metadata})
            for c, v in zip(chunks, vectors, strict=True)])

    def search(self, vector: np.ndarray, k: int = 10, flt: dict | None = None) -> list[Hit]:
        from qdrant_client import models
        qf = models.Filter(must=[models.FieldCondition(key=key, match=models.MatchValue(value=val))
                                 for key, val in flt.items()]) if flt else None
        res = self.client.query_points(self.collection, query=vector.tolist(), limit=k,
                                       query_filter=qf, with_payload=True).points
        return [Hit(Chunk(p.payload["text"], p.payload["source"], p.payload["chunk_id"], p.payload), p.score)
                for p in res]


class PgVectorStore:
    def __init__(self, dim: int = 1024, table: str = "doc_chunks"):
        if not table.isidentifier():
            raise ValueError(f"invalid table name: {table!r}")
        self.dim, self.table, self.url = dim, table, settings.database_url

    def _conn(self):
        import psycopg
        return psycopg.connect(self.url, autocommit=True)

    def init(self) -> None:
        with self._conn() as c:
            c.execute("CREATE EXTENSION IF NOT EXISTS vector")
            c.execute(f"""CREATE TABLE IF NOT EXISTS {self.table} (
                id TEXT PRIMARY KEY, source TEXT, text TEXT, metadata JSONB, embedding vector({self.dim}))""")
            c.execute(f"CREATE INDEX IF NOT EXISTS {self.table}_hnsw ON {self.table} "
                      f"USING hnsw (embedding vector_cosine_ops)")

    def add(self, chunks: list[Chunk], vectors: np.ndarray) -> None:
        self.init()
        with self._conn() as c, c.cursor() as cur:
            cur.executemany(
                f"INSERT INTO {self.table} VALUES (%s,%s,%s,%s,%s::vector) ON CONFLICT (id) DO UPDATE "
                f"SET text=excluded.text, metadata=excluded.metadata, embedding=excluded.embedding",
                [(ch.chunk_id, ch.source, ch.text, json.dumps(ch.metadata), str(v.tolist()))
                 for ch, v in zip(chunks, vectors, strict=True)])

    def search(self, vector: np.ndarray, k: int = 10, flt: dict | None = None) -> list[Hit]:
        vec = str(vector.tolist())
        with self._conn() as c:
            rows = c.execute(
                f"SELECT id, source, text, metadata, 1 - (embedding <=> %s::vector) AS score FROM {self.table} "
                f"WHERE metadata @> %s::jsonb ORDER BY embedding <=> %s::vector LIMIT %s",
                (vec, json.dumps(flt or {}), vec, k)).fetchall()
        return [Hit(Chunk(t, s, i, m), float(sc)) for i, s, t, m, sc in rows]


def get_vector_store(dim: int) -> VectorStore:
    backend = settings.vector_backend
    if backend == "chroma":
        return ChromaStore()
    if backend == "qdrant":
        return QdrantStore(dim=dim)
    if backend == "pgvector":
        return PgVectorStore(dim=dim)
    return InMemoryStore()
