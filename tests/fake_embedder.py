"""A free, deterministic stand-in for Voyage: "bag of words" vectors.

Each word is hashed into one of 256 slots; a text's vector counts its words per slot.
Texts sharing words get similar vectors. It doesn't understand meaning (real embeddings
do), but it is enough to test OUR code: chunking, the index, ranking, caching.
"""

from __future__ import annotations

import hashlib
import re

DIMENSIONS = 256


class FakeEmbedder:
    name = "fake:bag-of-words"

    def __init__(self) -> None:
        self.calls = 0  # how many times embed() was called (to test the cache)
        self.texts_embedded = 0

    def embed(self, texts: list[str], input_type: str) -> list[list[float]]:
        self.calls += 1
        self.texts_embedded += len(texts)
        return [self._vector(t) for t in texts]

    @staticmethod
    def _vector(text: str) -> list[float]:
        vector = [0.0] * DIMENSIONS
        for word in re.findall(r"[a-z0-9_]+", text.lower()):
            slot = int(hashlib.md5(word.encode()).hexdigest(), 16) % DIMENSIONS
            vector[slot] += 1.0
        return vector
