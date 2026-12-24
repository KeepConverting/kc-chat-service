"""What a stored passage looks like, and the interface every chunk store implements.

Only this service talks to the database (decided with Ramy, 21 Dec).
"""

from dataclasses import dataclass
from typing import Protocol


@dataclass
class StoredChunk:
    brand_domain: str
    product_external_id: str  # external e-commerce product id (Shopify or Salla)
    source: str
    page: int
    chunk_index: int
    language: str
    content: str
    embedding: list[float]


class ChunkStore(Protocol):
    async def replace_product(self, brand_domain: str, product_external_id: str, chunks: list[StoredChunk]) -> int:
        """Replace all passages for this brand and product. Returns how many old passages were removed."""
        ...
