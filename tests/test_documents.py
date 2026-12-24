import asyncio
import os
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

from app.main import app
from app.documents.chunking import MAX_CHARS, split_page
from app.documents.embeddings import FakeEmbedder, OpenAIEmbedder
from app.documents.ingest import chunk_store_dependency, embedder_dependency
from app.documents.stores import InMemoryChunkStore, PostgresChunkStore, StoredChunk
from app.settings import Settings, get_settings

KEY = "test-ingest-key"
BODY = {
    "brandDomain": "clara",
    "productId": "8123456789",
    "language": "en",
    "originalContentKey": "manuals/clara/8123456789.pdf",
    "pages": [
        {"page": 1, "content": "Welcome. This blender has three speeds."},
        {"page": 2, "content": "Cleaning: the jar is dishwasher safe.\n\n[Image: exploded view of the blade assembly]"},
        {"page": 3, "content": "   "},
    ],
}


@pytest.fixture
def ingest():
    store = InMemoryChunkStore()
    app.dependency_overrides[get_settings] = lambda: Settings(ingest_api_keys=KEY)
    app.dependency_overrides[embedder_dependency] = lambda: FakeEmbedder(8)
    app.dependency_overrides[chunk_store_dependency] = lambda: store
    yield TestClient(app), store
    app.dependency_overrides.clear()


def post(client, body=BODY, key=KEY):
    return client.post("/manuals/ingest", json=body, headers={"X-Api-Key": key} if key else {})


# --- the endpoint ---------------------------------------------------------------------------------------------

def test_ingest_saves_passages_with_page_and_source(ingest):
    client, store = ingest
    response = post(client)
    assert response.status_code == 200
    assert response.json() == {"pages": 2, "chunks": 2, "replaced": 0}
    assert [(r.page, r.chunk_index) for r in store.rows] == [(1, 0), (2, 0)]
    row = store.rows[1]
    assert row.source == BODY["originalContentKey"] and row.language == "en" and row.brand_domain == "clara"
    assert "[Image: exploded view" in row.content
    assert len(row.embedding) == 8


def test_reingest_replaces_only_that_product(ingest):
    client, store = ingest
    post(client)
    post(client, {**BODY, "productId": "other"})
    response = post(client, {**BODY, "pages": [{"page": 1, "content": "New manual."}]})
    assert response.json() == {"pages": 1, "chunks": 1, "replaced": 2}
    mine = [r.content for r in store.rows if r.product_external_id == "8123456789"]
    assert mine == ["New manual."]
    assert len([r for r in store.rows if r.product_external_id == "other"]) == 2


def test_failed_embedding_keeps_previous_manual(ingest):
    client, store = ingest
    post(client)

    class Broken:
        dimensions = 8

        async def embed(self, texts):
            raise RuntimeError("OpenAI down")

    app.dependency_overrides[embedder_dependency] = lambda: Broken()
    with pytest.raises(RuntimeError):
        post(client, {**BODY, "pages": [{"page": 1, "content": "New manual."}]})
    assert len(store.rows) == 2


@pytest.mark.parametrize("key,status", [(None, 401), ("wrong", 401)])
def test_ingest_needs_the_api_key(ingest, key, status):
    client, store = ingest
    assert post(client, key=key).status_code == status
    assert store.rows == []


def test_ingest_refused_when_no_keys_configured(ingest):
    client, _ = ingest
    app.dependency_overrides[get_settings] = lambda: Settings(ingest_api_keys="")
    assert post(client).status_code == 503


@pytest.mark.parametrize("change", [
    {"pages": []},
    {"pages": [{"page": 1, "content": " "}]},
    {"pages": [{"page": 1, "content": "a"}, {"page": 1, "content": "b"}]},
    {"pages": [{"page": 0, "content": "a"}]},
    {"language": "fr"},
    {"originalContentKey": ""},
])
def test_invalid_body_is_rejected(ingest, change):
    client, store = ingest
    assert post(client, {**BODY, **change}).status_code == 422
    assert store.rows == []


# --- splitting ------------------------------------------------------------------------------------------------

def test_short_page_is_one_passage():
    assert [c.content for c in split_page(4, "One line.")] == ["One line."]


def test_long_page_splits_within_limit_with_overlap():
    paragraphs = [f"Paragraph {i}. " + "The motor runs quietly at every speed setting. " * 8 for i in range(20)]
    chunks = split_page(7, "\n\n".join(paragraphs))
    assert len(chunks) > 1
    assert all(c.page == 7 for c in chunks)
    assert [c.chunk_index for c in chunks] == list(range(len(chunks)))
    assert all(len(c.content) <= MAX_CHARS for c in chunks)
    # The start of each passage repeats the end of the one before.
    assert chunks[1].content[:40] in chunks[0].content
    # Nothing is lost.
    for i in range(20):
        assert any(f"Paragraph {i}." in c.content for c in chunks)


def test_arabic_and_unbroken_text_split_within_limit():
    arabic = "هذا الخلاط سهل التنظيف ويمكن غسله في غسالة الصحون. " * 120
    assert all(len(c.content) <= MAX_CHARS for c in split_page(1, arabic))
    assert all(len(c.content) <= MAX_CHARS for c in split_page(1, "x" * 5000))


# --- OpenAI embeddings ----------------------------------------------------------------------------------------

def test_openai_embedder_batches_and_keeps_order():
    calls = []

    async def create(model, input, dimensions):
        calls.append(len(input))
        # Returned out of order on purpose: the adapter sorts by index.
        data = [SimpleNamespace(index=i, embedding=[float(len(t))]) for i, t in enumerate(input)][::-1]
        return SimpleNamespace(data=data)

    client = SimpleNamespace(embeddings=SimpleNamespace(create=create))
    embedder = OpenAIEmbedder("", "text-embedding-3-small", 1, client=client)
    texts = ["a" * (i % 7 + 1) for i in range(250)]
    vectors = asyncio.run(embedder.embed(texts))
    assert calls == [100, 100, 50]
    assert vectors == [[float(len(t))] for t in texts]


# --- Postgres (runs when TEST_DATABASE_URL points at a database with pgvector) ---------------------------------

PG_URL = os.environ.get("TEST_DATABASE_URL")


@pytest.mark.skipif(not PG_URL, reason="TEST_DATABASE_URL not set")
def test_postgres_replace_is_one_transaction():
    def row(content, dims=1536):
        return StoredChunk("clara", "p1", "k.pdf", 1, 0, "en", content, [0.1] * dims)

    async def run():
        import asyncpg

        # Run the migration on a plain connection first: the store's pool needs the vector type to exist.
        conn = await asyncpg.connect(PG_URL)
        try:
            await conn.execute("DROP TABLE IF EXISTS manual_chunks")
            with open("migrations/001_manual_chunks.sql") as f:
                await conn.execute(f.read())
        finally:
            await conn.close()
        store = PostgresChunkStore(PG_URL)
        pool = await store._get_pool()
        try:
            assert await store.replace_product("clara", "p1", [row("old 1"), row("old 2")]) == 0
            # A bad row (wrong vector size) fails the insert: the delete must be rolled back too.
            with pytest.raises(Exception):
                await store.replace_product("clara", "p1", [row("new"), row("bad", dims=3)])
            async with pool.acquire() as conn:
                kept = [r["content"] for r in await conn.fetch("SELECT content FROM manual_chunks ORDER BY id")]
            assert kept == ["old 1", "old 2"]
            assert await store.replace_product("clara", "p1", [row("new")]) == 2
        finally:
            await store.close()

    asyncio.run(run())
