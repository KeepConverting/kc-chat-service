"""Chunk store in Postgres + pgvector (private RDS on AWS).

replace_page() swaps one page's passages in one transaction: the old rows are deleted and the new ones inserted
together, so a failed ingest leaves that page as it was.
"""

from .base import StoredChunk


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

    async def replace_page(
        self, brand_domain: str, product_external_id: str, source: str, page: int, page_count: int,
        chunks: list[StoredChunk],
    ) -> int:
        pool = await self._get_pool()
        async with pool.acquire() as conn, conn.transaction():
            status = await conn.execute(
                """DELETE FROM chunks
                   WHERE brand_domain = $1 AND product_external_id = $2
                     AND (page = $3 OR page > $4 OR source <> $5)""",
                brand_domain, product_external_id, page, page_count, source,
            )
            if chunks:
                await conn.executemany(
                    """INSERT INTO chunks
                       (brand_domain, product_external_id, source, page, chunk_index, language, content, embedding)
                       VALUES ($1, $2, $3, $4, $5, $6, $7, $8)""",
                    [(c.brand_domain, c.product_external_id, c.source, c.page, c.chunk_index, c.language,
                      c.content, c.embedding) for c in chunks],
                )
        return int(status.split()[-1])
