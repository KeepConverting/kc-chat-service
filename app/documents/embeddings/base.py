"""The interface every embedding provider implements. The same embedder must embed the stored passages and, later,
each shopper's question."""

from typing import Protocol


class Embedder(Protocol):
    dimensions: int

    async def embed(self, texts: list[str]) -> list[list[float]]: ...
