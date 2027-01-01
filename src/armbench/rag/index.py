"""Step 3 of RAG: store the chunk vectors, and search them.

Search = "which chunk vectors point in the most similar direction to the question vector?"
That's COSINE SIMILARITY. If every vector has length 1, cosine similarity is just the dot
product, so searching ALL chunks at once is one matrix multiplication:

    scores = chunk_matrix @ question_vector      # one score per chunk, -1..1

No vector database needed at this size (a few hundred chunks). A vector DB does the same
thing, faster, for millions of chunks. Knowing this makes you good at interviews:
you can explain what a vector DB actually does.

CACHING: embedding costs money and time, so we save the vectors to .cache/ and reuse them
as long as the documents AND the embedding model are unchanged (checked with a hash).
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
from pydantic import BaseModel

from armbench.rag.chunking import Chunk, chunk_folder
from armbench.rag.embedder import Embedder

CACHE_FILE = Path(".cache") / "knowledge_index.json"


class Hit(BaseModel):
    chunk: Chunk
    score: float


def _normalise(vectors: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    return vectors / np.where(norms == 0, 1, norms)


def fingerprint(chunks: list[Chunk], embedder_name: str) -> str:
    h = hashlib.sha256(embedder_name.encode())
    for chunk in chunks:
        h.update(chunk.for_embedding().encode())
    return h.hexdigest()


class KnowledgeIndex:
    def __init__(self, chunks: list[Chunk], vectors: np.ndarray, embedder: Embedder) -> None:
        self.chunks = chunks
        self.vectors = _normalise(np.asarray(vectors, dtype=float))
        self.embedder = embedder

    @classmethod
    def build(cls, chunks: list[Chunk], embedder: Embedder) -> KnowledgeIndex:
        vectors = embedder.embed([c.for_embedding() for c in chunks], input_type="document")
        return cls(chunks, np.asarray(vectors), embedder)

    @classmethod
    def load_or_build(cls, folder: Path, root: Path, embedder: Embedder) -> KnowledgeIndex:
        """Reuse the cached vectors if nothing changed, otherwise rebuild and save."""
        chunks = chunk_folder(folder, root)
        key = fingerprint(chunks, embedder.name)
        cache = root / CACHE_FILE
        if cache.is_file():
            saved = json.loads(cache.read_text(encoding="utf-8"))
            if saved.get("fingerprint") == key:
                return cls(chunks, np.asarray(saved["vectors"]), embedder)
        index = cls.build(chunks, embedder)
        cache.parent.mkdir(exist_ok=True)
        payload = {"fingerprint": key, "vectors": index.vectors.tolist()}
        cache.write_text(json.dumps(payload), encoding="utf-8")
        return index

    def search(self, query: str, k: int = 3) -> list[Hit]:
        if not self.chunks:
            return []
        q = np.asarray(self.embedder.embed([query], input_type="query")[0], dtype=float)
        q = q / (np.linalg.norm(q) or 1)
        scores = self.vectors @ q
        best = np.argsort(-scores)[:k]
        return [Hit(chunk=self.chunks[i], score=float(scores[i])) for i in best]
