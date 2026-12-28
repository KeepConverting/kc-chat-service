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
    async def replace_page(
        self, brand_domain: str, product_external_id: str, source: str, page: int, page_count: int,
        chunks: list[StoredChunk],
    ) -> int:
        """Replace one page's passages for this brand and product, in one transaction.

        Also removes the product's passages from any other source (an older document) and from pages above
        page_count. Returns how many passages were removed.
        """
        ...
