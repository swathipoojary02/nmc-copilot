"""Chunk + embed the manuals into the configured vector DB (VECTOR_BACKEND=qdrant|chroma|pgvector)."""
from pathlib import Path

from app.config import settings
from app.rag.chunking import markdown_sections
from app.rag.embeddings import get_embedder
from app.rag.vectorstores import get_vector_store

if __name__ == "__main__":
    chunks = [c for p in sorted(Path(settings.corpus_dir).glob("*.md"))
              for c in markdown_sections(p.read_text(encoding="utf-8"), p.name)]
    vectors = get_embedder().embed([c.text for c in chunks])
    get_vector_store(vectors.shape[1]).add(chunks, vectors)
    print(f"indexed {len(chunks)} chunks into {settings.vector_backend} (dim={vectors.shape[1]})")
