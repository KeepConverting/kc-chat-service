"""Deterministic vectors from a hash of the text. For tests and local runs; no meaning, no API key."""

import hashlib
import math


class FakeEmbedder:
    def __init__(self, dimensions: int):
        self.dimensions = dimensions

    async def embed(self, texts: list[str]) -> list[list[float]]:
        vectors = []
        for text in texts:
            seed = hashlib.sha256(text.encode()).digest()
            raw = [((seed[i % len(seed)] + i * 31) % 256) - 127.5 for i in range(self.dimensions)]
            norm = math.sqrt(sum(x * x for x in raw)) or 1.0
            vectors.append([x / norm for x in raw])
        return vectors
