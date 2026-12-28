-- The chat service's own database (POC step 4). Only kc-chat-service reads and writes it.
-- brands -> products -> documents -> chunks, linked by foreign keys so the database itself keeps them consistent.
-- The vector size must match EMBEDDING_DIMENSIONS (1536 for text-embedding-3-small).
CREATE EXTENSION IF NOT EXISTS vector;

CREATE TABLE IF NOT EXISTS brands (
    id          BIGSERIAL PRIMARY KEY,
    domain      TEXT        NOT NULL UNIQUE,      -- first part of the store's URL, unique per brand
    created_at  TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE TABLE IF NOT EXISTS products (
    id           BIGSERIAL PRIMARY KEY,
    brand_id     BIGINT      NOT NULL REFERENCES brands (id) ON DELETE CASCADE,
    external_id  TEXT        NOT NULL,            -- external e-commerce product id (Shopify or Salla)
    created_at   TIMESTAMPTZ NOT NULL DEFAULT now(),
    UNIQUE (brand_id, external_id)
);

-- Any document about a product: a manual today, others (for example a certificate) later.
-- Each language version is its own document.
CREATE TABLE IF NOT EXISTS documents (
    id                    BIGSERIAL PRIMARY KEY,
    product_id            BIGINT      NOT NULL REFERENCES products (id) ON DELETE CASCADE,
    original_content_key  TEXT        NOT NULL,   -- where the original is stored (S3 key); PDF, image, Word...
    kind                  TEXT        NOT NULL DEFAULT 'manual',
    language              TEXT        NOT NULL,
    created_at            TIMESTAMPTZ NOT NULL DEFAULT now(),
    updated_at            TIMESTAMPTZ NOT NULL DEFAULT now(),
    UNIQUE (product_id, original_content_key)
);

CREATE TABLE IF NOT EXISTS chunks (
    id           BIGSERIAL PRIMARY KEY,
    document_id  BIGINT       NOT NULL REFERENCES documents (id) ON DELETE CASCADE,
    page         INTEGER      NOT NULL CHECK (page >= 1),
    chunk_index  INTEGER      NOT NULL CHECK (chunk_index >= 0),  -- order of the passage within its page
    content      TEXT         NOT NULL,
    embedding    vector(1536) NOT NULL,
    created_at   TIMESTAMPTZ  NOT NULL DEFAULT now(),
    UNIQUE (document_id, page, chunk_index)        -- also the index for "this document's page N"
);

-- Nearest-neighbour search by cosine distance (get_context, POC step 6), scoped to a product's document ids.
CREATE INDEX IF NOT EXISTS chunks_embedding ON chunks USING hnsw (embedding vector_cosine_ops);
