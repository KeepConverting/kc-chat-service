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
SOURCE = "manuals/clara/8123456789.pdf"
BASE = {"brandDomain": "clara", "productId": "8123456789", "language": "en", "originalContentKey": SOURCE,
        "pageCount": 3}
PAGE_1 = {**BASE, "page": 1, "content": "Welcome. This blender has three speeds."}
PAGE_2 = {**BASE, "page": 2, "content": "Cleaning: the jar is dishwasher safe.\n\n[Image: exploded view of the blade]"}


@pytest.fixture
def ingest():
    store = InMemoryChunkStore()
    app.dependency_overrides[get_settings] = lambda: Settings(ingest_api_keys=KEY)
    app.dependency_overrides[embedder_dependency] = lambda: FakeEmbedder(8)
    app.dependency_overrides[chunk_store_dependency] = lambda: store
    yield TestClient(app), store
    app.dependency_overrides.clear()


def post(client, body, key=KEY):
    return client.post("/manuals/ingest", json=body, headers={"X-Api-Key": key} if key else {})


def contents(store, product="8123456789"):
    return sorted((r.page, r.content) for r in store.rows if r.product_external_id == product)


# --- the endpoint ---------------------------------------------------------------------------------------------

def test_each_page_is_saved_with_page_and_source(ingest):
    client, store = ingest
    assert post(client, PAGE_1).json() == {"page": 1, "chunks": 1, "replaced": 0}
    assert post(client, PAGE_2).json() == {"page": 2, "chunks": 1, "replaced": 0}
    assert [(r.page, r.chunk_index) for r in store.rows] == [(1, 0), (2, 0)]
    row = store.rows[1]
    assert row.source == SOURCE and row.language == "en" and row.brand_domain == "clara"
    assert "[Image: exploded view" in row.content
    assert len(row.embedding) == 8


def test_resending_a_page_replaces_only_that_page(ingest):
    client, store = ingest
    post(client, PAGE_1)
    post(client, PAGE_2)
    assert post(client, {**PAGE_1, "content": "Updated page one."}).json()["replaced"] == 1
    assert contents(store) == [(1, "Updated page one."), (2, PAGE_2["content"])]


def test_other_products_are_untouched(ingest):
    client, store = ingest
    post(client, {**PAGE_1, "productId": "other"})
    post(client, PAGE_1)
    assert contents(store, "other") == [(1, PAGE_1["content"])]


def test_pages_beyond_page_count_are_removed(ingest):
    client, store = ingest
    for page in (1, 2, 3):
        post(client, {**BASE, "page": page, "content": f"Old page {page}."})
    # The new version of the manual has only 2 pages.
    response = post(client, {**BASE, "pageCount": 2, "page": 1, "content": "New page 1."})
    assert response.json()["replaced"] == 2  # old page 1 and old page 3
    assert contents(store) == [(1, "New page 1."), (2, "Old page 2.")]


def test_a_new_document_removes_the_old_one(ingest):
    client, store = ingest
    post(client, PAGE_1)
    post(client, PAGE_2)
    post(client, {**BASE, "originalContentKey": "manuals/clara/v2.pdf", "pageCount": 1, "page": 1, "content": "V2."})
    assert contents(store) == [(1, "V2.")]


def test_blank_page_clears_that_page(ingest):
    client, store = ingest
    post(client, PAGE_1)
    assert post(client, {**PAGE_1, "content": "   "}).json() == {"page": 1, "chunks": 0, "replaced": 1}
    assert store.rows == []


def test_failed_embedding_keeps_the_page(ingest):
    client, store = ingest
    post(client, PAGE_1)

    class Broken:
        dimensions = 8

        async def embed(self, texts):
            raise RuntimeError("OpenAI down")

    app.dependency_overrides[embedder_dependency] = lambda: Broken()
    with pytest.raises(RuntimeError):
        post(client, {**PAGE_1, "content": "New text."})
    assert contents(store) == [(1, PAGE_1["content"])]


@pytest.mark.parametrize("key,status", [(None, 401), ("wrong", 401)])
def test_ingest_needs_the_api_key(ingest, key, status):
    client, store = ingest
    assert post(client, PAGE_1, key=key).status_code == status
    assert store.rows == []


def test_ingest_refused_when_no_keys_configured(ingest):
    client, _ = ingest
    app.dependency_overrides[get_settings] = lambda: Settings(ingest_api_keys="")
    assert post(client, PAGE_1).status_code == 503


@pytest.mark.parametrize("change", [
    {"page": 0},
    {"page": 4},  # above pageCount
    {"pageCount": 0},
    {"language": "fr"},
    {"originalContentKey": ""},
    {"content": None},
])
def test_invalid_body_is_rejected(ingest, change):
    client, store = ingest
    assert post(client, {**PAGE_1, **change}).status_code == 422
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
def test_postgres_replace_page_is_one_transaction():
    def row(page, content, source="k.pdf", dims=1536):
        return StoredChunk("clara", "p1", source, page, 0, "en", content, [0.1] * dims)

    async def run():
        import asyncpg

        # Run the migration on a plain connection first: the store's pool needs the vector type to exist.
        conn = await asyncpg.connect(PG_URL)
        try:
            await conn.execute("DROP TABLE IF EXISTS chunks")
            with open("migrations/001_chunks.sql") as f:
                await conn.execute(f.read())
        finally:
            await conn.close()
        store = PostgresChunkStore(PG_URL)
        pool = await store._get_pool()

        async def saved():
            async with pool.acquire() as conn:
                return [(r["page"], r["content"])
                        for r in await conn.fetch("SELECT page, content FROM chunks ORDER BY page, id")]

        try:
            for page in (1, 2, 3):
                assert await store.replace_page("clara", "p1", "k.pdf", page, 3, [row(page, f"old {page}")]) == 0
            # A bad row (wrong vector size) fails the insert: the delete must be rolled back too.
            with pytest.raises(Exception):
                await store.replace_page("clara", "p1", "k.pdf", 1, 3, [row(1, "new"), row(1, "bad", dims=3)])
            assert await saved() == [(1, "old 1"), (2, "old 2"), (3, "old 3")]
            # Page 1 again, with the document now 2 pages long: old page 1 and page 3 go.
            assert await store.replace_page("clara", "p1", "k.pdf", 1, 2, [row(1, "new 1")]) == 2
            assert await saved() == [(1, "new 1"), (2, "old 2")]
            # A new document: everything from the old source goes. A blank page inserts nothing.
            assert await store.replace_page("clara", "p1", "v2.pdf", 1, 1, []) == 2
            assert await saved() == []
        finally:
            await store.close()

    asyncio.run(run())
