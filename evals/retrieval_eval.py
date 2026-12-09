"""Retrieval evaluation: Recall@k, MRR and nDCG for each retrieval mode and
chunking strategy, on the golden set. Runs offline.

    python -m evals.retrieval_eval

A chunk is 'relevant' if its section path contains one of the expected section names.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

from app.config import settings
from app.rag import chunking
from app.rag.retriever import HybridRetriever

GOLDEN = Path(__file__).with_name("golden_set.jsonl")


def load_golden() -> list[dict]:
    return [json.loads(line) for line in GOLDEN.read_text().splitlines() if line.strip()]


def build_chunks(strategy: str) -> list[chunking.Chunk]:
    out = []
    for p in sorted(Path(settings.corpus_dir).glob("*.md")):
        text = p.read_text()
        if strategy == "markdown":
            out += chunking.markdown_sections(text, p.name)
        else:
            meta, body = chunking.parse_frontmatter(text)
            # naive strategies lose the heading path -> tag sections by scanning for headings inside the chunk
            fn = chunking.fixed_size if strategy == "fixed" else chunking.recursive
            pieces = fn(body, p.name, 60, 10, meta) if strategy == "fixed" else fn(body, p.name, 60, meta)
            for c in pieces:
                c.metadata["section"] = " ".join(line.lstrip("# ") for line in c.text.splitlines() if line.startswith("#"))
            out += pieces
    return out


def is_relevant(chunk: chunking.Chunk, sections: list[str]) -> bool:
    hay = (chunk.metadata.get("section", "") + " " + chunk.text[:200]).lower()
    return any(s.lower() in hay for s in sections)


def metrics(ranked_rel: list[bool], k: int) -> dict:
    top = ranked_rel[:k]
    first = next((i for i, r in enumerate(ranked_rel) if r), None)
    dcg = sum(1 / math.log2(i + 2) for i, r in enumerate(top) if r)
    ideal = sum(1 / math.log2(i + 2) for i in range(min(k, sum(ranked_rel) or 1)))
    return {"hit@k": float(any(top)), "mrr": 0.0 if first is None else 1 / (first + 1),
            "ndcg@k": dcg / ideal if ideal else 0.0}


def evaluate(k: int = 3) -> dict:
    cases = [c for c in load_golden() if c["relevant_sections"]]
    results = {}
    for strategy in ("fixed", "recursive", "markdown"):
        retriever = HybridRetriever(build_chunks(strategy))
        for mode, rerank in (("bm25", False), ("vector", False), ("hybrid", False), ("hybrid", True)):
            agg = {"hit@k": 0.0, "mrr": 0.0, "ndcg@k": 0.0}
            for c in cases:
                hits = retriever.retrieve(c["question"], k=10, mode=mode, rerank=rerank)
                m = metrics([is_relevant(h.chunk, c["relevant_sections"]) for h in hits], k)
                for key in agg:
                    agg[key] += m[key] / len(cases)
            results[f"{strategy} {mode}{'+rerank' if rerank else ''}"] = {k2: round(v, 3) for k2, v in agg.items()}
    return results


if __name__ == "__main__":
    res = evaluate()
    print(f"{'config':28s} hit@3   MRR    nDCG@3")
    for name, m in res.items():
        print(f"{name:28s} {m['hit@k']:.3f}  {m['mrr']:.3f}  {m['ndcg@k']:.3f}")
