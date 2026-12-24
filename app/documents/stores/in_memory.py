"""Chunk store in a Python list. For local runs and tests: lost on restart."""

from .base import StoredChunk


class InMemoryChunkStore:
    def __init__(self):
        self.rows: list[StoredChunk] = []

    async def replace_product(self, brand_domain: str, product_external_id: str, chunks: list[StoredChunk]) -> int:
        keep = [r for r in self.rows
                if not (r.brand_domain == brand_domain and r.product_external_id == product_external_id)]
        removed = len(self.rows) - len(keep)
        self.rows = keep + list(chunks)
        return removed
