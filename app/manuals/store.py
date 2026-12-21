"""Where manual passages are saved. Only this service talks to the database (decided with Ramy, 21 Dec).

replace_product() swaps a product's passages in one transaction: the old rows are deleted and the new ones
inserted together, so a failed ingest leaves the previous manual in place.
"""

from dataclasses import dataclass
from typing import Protocol

from app.settings import Settings


@dataclass
class StoredChunk:
    brand_domain: str
    product_id: str
    source: str
    page: int
    chunk_index: int
    language: str
    content: str
    embedding: list[float]


class ChunkStore(Protocol):
    async def replace_product(self, brand_domain: str, product_id: str, chunks: list[StoredChunk]) -> int:
        """Replace all passages for this brand and product. Returns how many old passages were removed."""
        ...


class InMemoryChunkStore:
    def __init__(self):
        self.rows: list[StoredChunk] = []

    async def replace_product(self, brand_domain: str, product_id: str, chunks: list[StoredChunk]) -> int:
        keep = [r for r in self.rows if not (r.brand_domain == brand_domain and r.product_id == product_id)]
        removed = len(self.rows) - len(keep)
        self.rows = keep + list(chunks)
        return removed


class PostgresChunkStore:
    def __init__(self, database_url: str):
        self.database_url = database_url
        self._pool = None

    async def _get_pool(self):
        if self._pool is None:
            import asyncpg
            from pgvector.asyncpg import register_vector

            self._pool = await asyncpg.create_pool(self.database_url, min_size=1, max_size=5, init=register_vector)
        return self._pool

    async def close(self) -> None:
        if self._pool is not None:
            await self._pool.close()
            self._pool = None

    async def replace_product(self, brand_domain: str, product_id: str, chunks: list[StoredChunk]) -> int:
        pool = await self._get_pool()
        async with pool.acquire() as conn, conn.transaction():
            status = await conn.execute(
                "DELETE FROM manual_chunks WHERE brand_domain = $1 AND product_id = $2", brand_domain, product_id
            )
            await conn.executemany(
                """INSERT INTO manual_chunks
                   (brand_domain, product_id, source, page, chunk_index, language, content, embedding)
                   VALUES ($1, $2, $3, $4, $5, $6, $7, $8)""",
                [(c.brand_domain, c.product_id, c.source, c.page, c.chunk_index, c.language, c.content,
                  c.embedding) for c in chunks],
            )
        return int(status.split()[-1])


def create_chunk_store(settings: Settings) -> ChunkStore:
    if settings.database_url:
        return PostgresChunkStore(settings.database_url)
    return InMemoryChunkStore()
