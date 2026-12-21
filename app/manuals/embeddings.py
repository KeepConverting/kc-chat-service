"""Embedding adapters. The same adapter must embed the stored passages and, later, each shopper's question."""

import hashlib
import math
from typing import Protocol

from app.settings import Settings

# OpenAI accepts up to 2,048 inputs per request; smaller batches keep each request quick.
BATCH_SIZE = 100


class Embedder(Protocol):
    dimensions: int

    async def embed(self, texts: list[str]) -> list[list[float]]: ...


class FakeEmbedder:
    """Deterministic vectors from a hash of the text. For tests and local runs; no meaning, no API key."""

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


class OpenAIEmbedder:
    def __init__(self, api_key: str, model: str, dimensions: int, client=None):
        if not api_key and client is None:
            raise ValueError("OPENAI_API_KEY is not set")
        from openai import AsyncOpenAI

        self.model = model
        self.dimensions = dimensions
        self.client = client or AsyncOpenAI(api_key=api_key)

    async def embed(self, texts: list[str]) -> list[list[float]]:
        vectors: list[list[float]] = []
        for start in range(0, len(texts), BATCH_SIZE):
            response = await self.client.embeddings.create(
                model=self.model, input=texts[start:start + BATCH_SIZE], dimensions=self.dimensions
            )
            vectors += [item.embedding for item in sorted(response.data, key=lambda d: d.index)]
        return vectors


def create_embedder(settings: Settings) -> Embedder:
    if settings.embedding_provider == "fake":
        return FakeEmbedder(settings.embedding_dimensions)
    if settings.embedding_provider == "openai":
        return OpenAIEmbedder(settings.openai_api_key, settings.embedding_model, settings.embedding_dimensions)
    raise ValueError(f"Unknown EMBEDDING_PROVIDER: {settings.embedding_provider!r}")
