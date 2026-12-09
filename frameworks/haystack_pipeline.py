"""Haystack 2.x version: hybrid RAG as a declarative pipeline graph.
BM25 retriever + embedding retriever -> DocumentJoiner(RRF) -> PromptBuilder -> Bedrock generator.
pip install haystack-ai amazon-bedrock-haystack
"""
from __future__ import annotations

from pathlib import Path

from haystack import Document, Pipeline
from haystack.components.builders import PromptBuilder
from haystack.components.joiners import DocumentJoiner
from haystack.components.retrievers.in_memory import InMemoryBM25Retriever, InMemoryEmbeddingRetriever
from haystack.document_stores.in_memory import InMemoryDocumentStore
from haystack_integrations.components.embedders.amazon_bedrock import (
    AmazonBedrockDocumentEmbedder,
    AmazonBedrockTextEmbedder,
)
from haystack_integrations.components.generators.amazon_bedrock import AmazonBedrockGenerator

from app.config import settings
from app.rag.chunking import markdown_sections

store = InMemoryDocumentStore()  # swap for QdrantDocumentStore / PgvectorDocumentStore in prod
docs = [Document(content=c.text, meta={**c.metadata, "chunk_id": c.chunk_id, "source": c.source})
        for p in Path(settings.corpus_dir).glob("*.md") for c in markdown_sections(p.read_text(), p.name)]
store.write_documents(AmazonBedrockDocumentEmbedder(model=settings.embed_model_id).run(docs)["documents"])

TEMPLATE = """Answer from the documents only and cite chunk ids.
{% for d in documents %}[{{ d.meta.chunk_id }}] {{ d.content }}
{% endfor %}
Question: {{ question }}"""

pipe = Pipeline()
pipe.add_component("text_embedder", AmazonBedrockTextEmbedder(model=settings.embed_model_id))
pipe.add_component("bm25", InMemoryBM25Retriever(document_store=store, top_k=10))
pipe.add_component("dense", InMemoryEmbeddingRetriever(document_store=store, top_k=10))
pipe.add_component("joiner", DocumentJoiner(join_mode="reciprocal_rank_fusion", top_k=4))
pipe.add_component("prompt", PromptBuilder(template=TEMPLATE))
pipe.add_component("llm", AmazonBedrockGenerator(model=settings.bedrock_model_id))
pipe.connect("text_embedder.embedding", "dense.query_embedding")
pipe.connect("bm25", "joiner")
pipe.connect("dense", "joiner")
pipe.connect("joiner", "prompt.documents")
pipe.connect("prompt", "llm")

if __name__ == "__main__":
    q = "What does upsOutputSource value 5 mean?"
    out = pipe.run({"text_embedder": {"text": q}, "bm25": {"query": q}, "prompt": {"question": q}})
    print(out["llm"]["replies"][0])
