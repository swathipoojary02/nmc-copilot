"""Chunking strategies (compare them in evals/ — chunking is the #1 RAG lever).

1. fixed_size        : N words with overlap. Simple baseline.
2. recursive         : split on paragraph -> sentence -> word until under size.
3. markdown_sections : split on headings and keep the heading path as metadata
                       ("Alarms > ON_BATTERY > Causes"). Best for manuals.
"""
from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass, field


@dataclass
class Chunk:
    text: str
    source: str
    chunk_id: str
    metadata: dict = field(default_factory=dict)


def _cid(source: str, i: int, text: str) -> str:
    return f"{source}#{i}-{hashlib.sha1(text.encode()).hexdigest()[:8]}"


def fixed_size(text: str, source: str, size: int = 120, overlap: int = 20, metadata: dict | None = None) -> list[Chunk]:
    if overlap >= size:
        raise ValueError("overlap must be smaller than size")
    words = text.split()
    out, i, n = [], 0, 0
    while i < len(words):
        piece = " ".join(words[i:i + size])
        out.append(Chunk(piece, source, _cid(source, n, piece), dict(metadata or {})))
        n += 1
        if i + size >= len(words):
            break
        i += size - overlap
    return out


def recursive(text: str, source: str, max_words: int = 120, metadata: dict | None = None) -> list[Chunk]:
    seps = [r"\n\s*\n", r"(?<=[.!?])\s+", r"\s+"]

    def split(t: str, level: int) -> list[str]:
        if len(t.split()) <= max_words or level >= len(seps):
            return [t.strip()] if t.strip() else []
        parts, buf = re.split(seps[level], t), ""
        result: list[str] = []
        for p in parts:
            cand = f"{buf} {p}".strip() if buf else p
            if len(cand.split()) <= max_words:
                buf = cand
            else:
                if buf:
                    result.append(buf)
                if len(p.split()) > max_words:
                    result.extend(split(p, level + 1))
                    buf = ""
                else:
                    buf = p
        if buf:
            result.append(buf)
        return result

    return [Chunk(p, source, _cid(source, i, p), dict(metadata or {})) for i, p in enumerate(split(text, 0))]


_FRONTMATTER = re.compile(r"^---\n(.*?)\n---\n", re.DOTALL)


def parse_frontmatter(text: str) -> tuple[dict, str]:
    m = _FRONTMATTER.match(text)
    if not m:
        return {}, text
    meta = {}
    for line in m.group(1).splitlines():
        if ":" in line:
            k, v = line.split(":", 1)
            v = v.strip()
            meta[k.strip()] = [x.strip() for x in v.strip("[]").split(",")] if v.startswith("[") else v
    return meta, text[m.end():]


def markdown_sections(text: str, source: str, max_words: int = 180) -> list[Chunk]:
    meta, body = parse_frontmatter(text)
    chunks: list[Chunk] = []
    path: list[str] = []
    buf: list[str] = []

    def flush() -> None:
        content = "\n".join(buf).strip()
        if not content:
            return
        heading = " > ".join(path)
        for piece in recursive(content, source, max_words):
            # prepend heading path: improves both BM25 and embeddings ("contextual chunk headers")
            text_with_ctx = f"{heading}\n{piece.text}" if heading else piece.text
            chunks.append(Chunk(text_with_ctx, source, _cid(source, len(chunks), text_with_ctx),
                                {**meta, "section": heading}))

    for line in body.splitlines():
        m = re.match(r"^(#{1,6})\s+(.*)", line)
        if m:
            flush()
            buf = []
            level = len(m.group(1))
            path = path[: level - 1] + [m.group(2).strip()]
        else:
            buf.append(line)
    flush()
    return chunks
