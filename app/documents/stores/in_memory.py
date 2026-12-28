"""Chunk store in a Python list. For local runs and tests: lost on restart."""

from .base import StoredChunk


class InMemoryChunkStore:
    def __init__(self):
        self.rows: list[StoredChunk] = []

    async def replace_page(
        self, brand_domain: str, product_external_id: str, source: str, page: int, page_count: int,
        chunks: list[StoredChunk],
    ) -> int:
        def removed(r: StoredChunk) -> bool:
            return (r.brand_domain == brand_domain and r.product_external_id == product_external_id
                    and (r.page == page or r.page > page_count or r.source != source))

        keep = [r for r in self.rows if not removed(r)]
        count = len(self.rows) - len(keep)
        self.rows = keep + list(chunks)
        return count
