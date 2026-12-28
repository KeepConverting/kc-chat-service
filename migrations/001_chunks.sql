-- Document passages and their embeddings (POC step 4). Only kc-chat-service reads and writes this table.
-- The vector size must match EMBEDDING_DIMENSIONS (1536 for text-embedding-3-small).
CREATE EXTENSION IF NOT EXISTS vector;

CREATE TABLE IF NOT EXISTS chunks (
    id                  BIGSERIAL PRIMARY KEY,
    brand_domain        TEXT         NOT NULL,
    product_external_id TEXT         NOT NULL,   -- external e-commerce product id (Shopify or Salla)
    source              TEXT         NOT NULL,   -- the original document's S3 key
    page                INTEGER      NOT NULL,
    chunk_index         INTEGER      NOT NULL,   -- order of the passage within the page
    language            TEXT         NOT NULL,
    content             TEXT         NOT NULL,
    embedding           vector(1536) NOT NULL,
    created_at          TIMESTAMPTZ  NOT NULL DEFAULT now()
);

-- Every search and every re-ingest is for one brand and product.
CREATE INDEX IF NOT EXISTS chunks_brand_product ON chunks (brand_domain, product_external_id, page);
-- Nearest-neighbour search by cosine distance (get_context, POC step 6).
CREATE INDEX IF NOT EXISTS chunks_embedding ON chunks USING hnsw (embedding vector_cosine_ops);
