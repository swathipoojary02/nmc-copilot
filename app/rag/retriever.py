"""Hybrid retrieval = BM25 (lexical) + vector (semantic) fused with Reciprocal
Rank Fusion, metadata pre-filtering, then a reranker on the fused top-N.

    RRF(d) = sum_over_rankers 1 / (k + rank_r(d))     (k = 60 by convention)

RRF uses ranks, not raw scores, so we never have to normalise BM25 scores
(unbounded) against cosine similarity ([-1, 1]).
"""
from __future__ import annotations

from collections import defaultdict
from pathlib import Path

from app.config import settings
from app.models import Citation
from app.rag.bm25 import BM25, tokenize
from app.rag.chunking import Chunk, markdown_sections
from app.rag.embeddings import get_embedder
from app.rag.vectorstores import Hit, InMemoryStore, _matches, get_vector_store


def rrf_fuse(rankings: list[list[str]], k: int = 60) -> list[tuple[str, float]]:
    scores: dict[str, float] = defaultdict(float)
    for ranking in rankings:
        for rank, doc_id in enumerate(ranking, start=1):
            scores[doc_id] += 1.0 / (k + rank)
    return sorted(scores.items(), key=lambda x: x[1], reverse=True)


class LexicalOverlapReranker:
    """Offline stand-in for a cross-encoder: query-term coverage + phrase bonus."""

    def rerank(self, query: str, hits: list[Hit], top_n: int) -> list[Hit]:
        q = set(tokenize(query))
        def score(h: Hit) -> float:
            d = set(tokenize(h.chunk.text))
            coverage = len(q & d) / max(len(q), 1)
            exact = sum(1 for t in q if "_" in t and t in d)  # alarm codes like on_battery
            return coverage + 0.5 * exact
        return [Hit(h.chunk, score(h)) for h in sorted(hits, key=score, reverse=True)[:top_n]]


class BedrockReranker:
    """Amazon Bedrock Rerank API (e.g. Cohere Rerank / Amazon Rerank model ARN)."""

    def __init__(self, model_arn: str):
        import boto3
        self.client = boto3.client("bedrock-agent-runtime", region_name=settings.aws_region)
        self.model_arn = model_arn

    def rerank(self, query: str, hits: list[Hit], top_n: int) -> list[Hit]:
        if not hits:
            return []
        resp = self.client.rerank(
            queries=[{"type": "TEXT", "textQuery": {"text": query}}],
            sources=[{"type": "INLINE", "inlineDocumentSource": {"type": "TEXT", "textDocument": {"text": h.chunk.text}}}
                     for h in hits],
            rerankingConfiguration={"type": "BEDROCK_RERANKING_MODEL", "bedrockRerankingConfiguration": {
                "numberOfResults": min(top_n, len(hits)), "modelConfiguration": {"modelArn": self.model_arn}}},
        )
        return [Hit(hits[r["index"]].chunk, r["relevanceScore"]) for r in resp["results"]]


class HybridRetriever:
    def __init__(self, chunks: list[Chunk], rrf_k: int = 60):
        self.chunks = chunks
        self.by_id = {c.chunk_id: c for c in chunks}
        self.bm25 = BM25([c.text for c in chunks])
        self.embedder = get_embedder()
        vectors = self.embedder.embed([c.text for c in chunks])
        self.store = get_vector_store(vectors.shape[1])
        self.store.add(chunks, vectors)
        self.reranker = BedrockReranker(settings.rerank_model_arn) if settings.rerank_model_arn \
            else LexicalOverlapReranker()
        self.rrf_k = rrf_k

    @classmethod
    def from_corpus(cls, corpus_dir: str | None = None) -> HybridRetriever:
        chunks: list[Chunk] = []
        for p in sorted(Path(corpus_dir or settings.corpus_dir).glob("*.md")):
            chunks.extend(markdown_sections(p.read_text(encoding="utf-8"), p.name))
        return cls(chunks)

    def lexical(self, query: str, k: int, flt: dict | None) -> list[str]:
        ranked = [(i, s) for i, s in self.bm25.top_k(query, k * 3) if _matches(self.chunks[i].metadata, flt)]
        return [self.chunks[i].chunk_id for i, _ in ranked[:k]]

    def semantic(self, query: str, k: int, flt: dict | None) -> list[str]:
        q = self.embedder.embed([query])[0]
        return [h.chunk.chunk_id for h in self.store.search(q, k, flt)]

    def retrieve(self, query: str, k: int = 4, candidates: int = 20, flt: dict | None = None,
                 mode: str = "hybrid", rerank: bool = True) -> list[Hit]:
        rankings = []
        if mode in ("hybrid", "bm25"):
            rankings.append(self.lexical(query, candidates, flt))
        if mode in ("hybrid", "vector"):
            rankings.append(self.semantic(query, candidates, flt))
        fused = [Hit(self.by_id[cid], s) for cid, s in rrf_fuse(rankings, self.rrf_k) if cid in self.by_id]
        return self.reranker.rerank(query, fused, k) if rerank else fused[:k]

    @staticmethod
    def to_citations(hits: list[Hit]) -> list[Citation]:
        return [Citation(source=h.chunk.source, chunk_id=h.chunk.chunk_id, snippet=h.chunk.text[:240])
                for h in hits]


LIST_METADATA_KEYS = {"product_line"}


class BedrockKBRetriever:
    """Managed alternative: Bedrock Knowledge Bases (S3 -> chunk -> embed -> OpenSearch/Aurora pgvector).
    overrideSearchType=HYBRID gives BM25+vector server-side; filters use KB metadata JSON files."""

    def __init__(self, kb_id: str | None = None):
        import boto3
        self.client = boto3.client("bedrock-agent-runtime", region_name=settings.aws_region)
        self.kb_id = kb_id or settings.knowledge_base_id

    def retrieve(self, query: str, k: int = 4, flt: dict | None = None, **_) -> list[Hit]:
        vcfg: dict = {"numberOfResults": k, "overrideSearchType": "HYBRID"}
        if flt:
            # product_line is a list-valued attribute in the metadata sidecars -> listContains, not equals
            conds = [{("listContains" if key in LIST_METADATA_KEYS else "equals"): {"key": key, "value": val}}
                     for key, val in flt.items()]
            vcfg["filter"] = conds[0] if len(conds) == 1 else {"andAll": conds}
        resp = self.client.retrieve(knowledgeBaseId=self.kb_id, retrievalQuery={"text": query},
                                    retrievalConfiguration={"vectorSearchConfiguration": vcfg})
        hits = []
        for i, r in enumerate(resp["retrievalResults"]):
            uri = r.get("location", {}).get("s3Location", {}).get("uri", "kb")
            hits.append(Hit(Chunk(r["content"]["text"], uri, f"{uri}#{i}", r.get("metadata", {})), r.get("score", 0.0)))
        return hits

    to_citations = staticmethod(HybridRetriever.to_citations)


_retriever = None


def get_retriever():
    global _retriever
    if _retriever is None:
        _retriever = BedrockKBRetriever() if settings.knowledge_base_id else HybridRetriever.from_corpus()
    return _retriever


__all__ = ["HybridRetriever", "BedrockKBRetriever", "rrf_fuse", "get_retriever", "InMemoryStore"]
