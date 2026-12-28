"""Document store in Postgres + pgvector (private RDS on AWS). Tables: migrations/001_schema.sql."""

from .base import DocumentRef, NewChunk, PageResult, StoredDocument


class PostgresDocumentStore:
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

    async def replace_page(self, ref: DocumentRef, language: str, page: int, chunks: list[NewChunk]) -> PageResult:
        pool = await self._get_pool()
        async with pool.acquire() as conn, conn.transaction():
            # Upserts, so pages of the same document can arrive in parallel.
            brand_id = await conn.fetchval(
                """INSERT INTO brands (domain) VALUES ($1)
                   ON CONFLICT (domain) DO UPDATE SET domain = EXCLUDED.domain RETURNING id""",
                ref.brand_domain,
            )
            product_id = await conn.fetchval(
                """INSERT INTO products (brand_id, external_id) VALUES ($1, $2)
                   ON CONFLICT (brand_id, external_id) DO UPDATE SET external_id = EXCLUDED.external_id
                   RETURNING id""",
                brand_id, ref.product_external_id,
            )
            document_id = await conn.fetchval(
                """INSERT INTO documents (product_id, original_content_key, language) VALUES ($1, $2, $3)
                   ON CONFLICT (product_id, original_content_key)
                   DO UPDATE SET language = EXCLUDED.language, updated_at = now()
                   RETURNING id""",
                product_id, ref.original_content_key, language,
            )
            status = await conn.execute("DELETE FROM chunks WHERE document_id = $1 AND page = $2", document_id, page)
            if chunks:
                await conn.executemany(
                    """INSERT INTO chunks (document_id, page, chunk_index, content, embedding)
                       VALUES ($1, $2, $3, $4, $5)""",
                    [(document_id, c.page, c.chunk_index, c.content, c.embedding) for c in chunks],
                )
        return PageResult(document_id=document_id, replaced=int(status.split()[-1]))

    async def list_documents(
        self, brand_domain: str, product_external_id: str, original_content_key: str | None = None
    ) -> list[StoredDocument]:
        pool = await self._get_pool()
        rows = await pool.fetch(
            """SELECT d.id, d.original_content_key, d.kind, d.language, d.updated_at,
                      COUNT(DISTINCT c.page) AS pages, MAX(c.page) AS last_page, COUNT(c.id) AS chunks
               FROM documents d
               JOIN products p ON p.id = d.product_id
               JOIN brands b ON b.id = p.brand_id
               LEFT JOIN chunks c ON c.document_id = d.id
               WHERE b.domain = $1 AND p.external_id = $2
                 AND ($3::text IS NULL OR d.original_content_key = $3)
               GROUP BY d.id
               ORDER BY d.id""",
            brand_domain, product_external_id, original_content_key,
        )
        return [StoredDocument(r["id"], r["original_content_key"], r["kind"], r["language"], r["pages"],
                               r["last_page"], r["chunks"], r["updated_at"]) for r in rows]

    async def delete_document(self, ref: DocumentRef) -> tuple[int, int] | None:
        pool = await self._get_pool()
        async with pool.acquire() as conn, conn.transaction():
            row = await conn.fetchrow(
                """SELECT d.id, (SELECT COUNT(*) FROM chunks c WHERE c.document_id = d.id) AS chunks
                   FROM documents d
                   JOIN products p ON p.id = d.product_id
                   JOIN brands b ON b.id = p.brand_id
                   WHERE b.domain = $1 AND p.external_id = $2 AND d.original_content_key = $3
                   FOR UPDATE OF d""",
                ref.brand_domain, ref.product_external_id, ref.original_content_key,
            )
            if row is None:
                return None
            await conn.execute("DELETE FROM documents WHERE id = $1", row["id"])  # chunks go with it (CASCADE)
        return row["id"], row["chunks"]
