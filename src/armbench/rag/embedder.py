"""Step 2 of RAG: turn text into vectors (lists of numbers) where similar MEANING gives
nearby vectors. "arm can't reach far enough" ends up close to "workspace x limit", even
though they share no words. That's what keyword search (search_code) can't do.

Same trick as the fake Claude: code depends on a small Protocol, so tests can pass a
free, deterministic fake and production passes the real Voyage client.
"""

from __future__ import annotations

from typing import Literal, Protocol

InputType = Literal["document", "query"]
DEFAULT_EMBED_MODEL = "voyage-4-lite"  # cheap and good; change here to compare models


class Embedder(Protocol):
    name: str  # part of the cache key: vectors from different models don't mix

    def embed(self, texts: list[str], input_type: InputType) -> list[list[float]]: ...


class VoyageEmbedder:
    """Real embeddings via Voyage AI (reads VOYAGE_API_KEY from the environment).

    input_type matters: documents and questions are embedded slightly differently
    ("document" vs "query"), which improves search quality.
    """

    BATCH = 64  # texts per API call

    def __init__(self, model: str = DEFAULT_EMBED_MODEL) -> None:
        import voyageai  # imported here so tests and the robot never need the package

        self._client = voyageai.Client()
        self.model = model
        self.name = f"voyage:{model}"

    def embed(self, texts: list[str], input_type: InputType) -> list[list[float]]:
        vectors: list[list[float]] = []
        for i in range(0, len(texts), self.BATCH):
            batch = texts[i : i + self.BATCH]
            result = self._client.embed(batch, model=self.model, input_type=input_type)
            vectors += result.embeddings
        return vectors
