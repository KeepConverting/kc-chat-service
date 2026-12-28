import asyncio
import json
import logging
import os
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

from app.documents.api import document_store_dependency, embedder_dependency
from app.documents.chunking import MAX_CHARS, split_page
from app.documents.embeddings import FakeEmbedder, OpenAIEmbedder
from app.documents.stores import DocumentRef, InMemoryDocumentStore, NewChunk, PostgresDocumentStore
from app.logs import JsonFormatter
from app.main import app
from app.settings import Settings, get_settings

KEY = "test-ingest-key"
SOURCE = "manuals/clara/8123456789-en.pdf"
WHERE = {"brandDomain": "clara", "productId": "8123456789", "originalContentKey": SOURCE}
PAGE_1 = {**WHERE, "language": "en", "page": 1, "content": "Welcome. This blender has three speeds."}
PAGE_2 = {**WHERE, "language": "en", "page": 2,
          "content": "Cleaning: the jar is dishwasher safe.\n\n[Image: exploded view of the blade]"}


@pytest.fixture
def api():
    store = InMemoryDocumentStore()
    app.dependency_overrides[get_settings] = lambda: Settings(ingest_api_keys=KEY)
    app.dependency_overrides[embedder_dependency] = lambda: FakeEmbedder(8)
    app.dependency_overrides[document_store_dependency] = lambda: store
    yield TestClient(app), store
    app.dependency_overrides.clear()


H = {"X-Api-Key": KEY}


def put(client, body, headers=H):
    return client.put("/documents/pages", json=body, headers=headers)


def get(client, **params):
    params = {k: v for k, v in {**WHERE, **params}.items() if v is not None}
    return client.get("/documents", params=params, headers=H)


def stored(store, key=SOURCE):
    ref = DocumentRef("clara", "8123456789", key)
    doc = store.documents.get(ref)
    return [] if doc is None else sorted((c.page, c.chunk_index, c.content) for c in store.chunks[doc["id"]])


# --- PUT /documents/pages -------------------------------------------------------------------------------------

def test_put_page_saves_passages(api):
    client, store = api
    assert put(client, PAGE_1).json() == {"documentId": 1, "page": 1, "chunks": 1, "replaced": 0}
    assert put(client, PAGE_2).json() == {"documentId": 1, "page": 2, "chunks": 1, "replaced": 0}
    assert [p for p, _, _ in stored(store)] == [1, 2]
    assert "[Image: exploded view" in stored(store)[1][2]
    assert len(store.chunks[1][0].embedding) == 8


def test_resending_a_page_replaces_only_that_page(api):
    client, store = api
    put(client, PAGE_1)
    put(client, PAGE_2)
    assert put(client, {**PAGE_1, "content": "Updated page one."}).json()["replaced"] == 1
    assert stored(store) == [(1, 0, "Updated page one."), (2, 0, PAGE_2["content"])]


def test_each_language_version_is_its_own_document(api):
    client, store = api
    put(client, PAGE_1)
    arabic = {**PAGE_1, "originalContentKey": "manuals/clara/8123456789-ar.pdf", "language": "ar",
              "content": "الخلاط يعمل بثلاث سرعات."}
    assert put(client, arabic).json()["documentId"] == 2
    assert stored(store) == [(1, 0, PAGE_1["content"])]  # the English one is untouched
    langs = [(d["originalContentKey"], d["language"]) for d in get(client, originalContentKey=None).json()["documents"]]
    assert langs == [(SOURCE, "en"), ("manuals/clara/8123456789-ar.pdf", "ar")]


def test_blank_page_clears_that_page(api):
    client, store = api
    put(client, PAGE_1)
    assert put(client, {**PAGE_1, "content": "  "}).json() == {"documentId": 1, "page": 1, "chunks": 0, "replaced": 1}
    assert stored(store) == []


def test_failed_embedding_keeps_the_page(api):
    client, store = api
    put(client, PAGE_1)

    class Broken:
        dimensions = 8

        async def embed(self, texts):
            raise RuntimeError("OpenAI down")

    app.dependency_overrides[embedder_dependency] = lambda: Broken()
    with pytest.raises(RuntimeError):
        put(client, {**PAGE_1, "content": "New text."})
    assert stored(store) == [(1, 0, PAGE_1["content"])]


@pytest.mark.parametrize("change", [
    {"page": 0}, {"language": "fr"}, {"originalContentKey": ""}, {"content": None}, {"productId": ""},
])
def test_invalid_page_is_rejected(api, change):
    client, store = api
    assert put(client, {**PAGE_1, **change}).status_code == 422
    assert store.documents == {}


# --- GET /documents -------------------------------------------------------------------------------------------

def test_get_returns_pages_and_passages(api):
    client, _ = api
    put(client, PAGE_1)
    put(client, {**PAGE_2, "page": 5})
    body = get(client).json()
    assert body["brandDomain"] == "clara" and body["productId"] == "8123456789"
    (doc,) = body["documents"]
    assert {k: doc[k] for k in ("documentId", "originalContentKey", "kind", "language", "pages", "lastPage",
                                "chunks")} == {
        "documentId": 1, "originalContentKey": SOURCE, "kind": "manual", "language": "en",
        "pages": 2, "lastPage": 5, "chunks": 2,
    }


def test_get_for_unknown_product_is_empty(api):
    client, _ = api
    assert get(client, productId="nothing").json()["documents"] == []


# --- DELETE /documents ----------------------------------------------------------------------------------------

def test_delete_removes_the_document_and_its_passages(api):
    client, store = api
    put(client, PAGE_1)
    put(client, PAGE_2)
    response = client.delete("/documents", params=WHERE, headers=H)
    assert response.json() == {"documentId": 1, "deletedChunks": 2}
    assert get(client).json()["documents"] == []


def test_delete_unknown_document_is_404(api):
    client, _ = api
    assert client.delete("/documents", params=WHERE, headers=H).status_code == 404


def test_delete_needs_the_document_key(api):
    client, _ = api
    params = {k: v for k, v in WHERE.items() if k != "originalContentKey"}
    assert client.delete("/documents", params=params, headers=H).status_code == 422


# --- auth -----------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("headers", [{}, {"X-Api-Key": "wrong"}])
def test_every_endpoint_needs_the_key(api, headers):
    client, store = api
    assert put(client, PAGE_1, headers=headers).status_code == 401
    assert client.get("/documents", params=WHERE, headers=headers).status_code == 401
    assert client.delete("/documents", params=WHERE, headers=headers).status_code == 401
    assert store.documents == {}


def test_refused_when_no_keys_configured(api):
    client, _ = api
    app.dependency_overrides[get_settings] = lambda: Settings(ingest_api_keys="")
    assert put(client, PAGE_1).status_code == 503


# --- structured logs ------------------------------------------------------------------------------------------

def test_page_saved_log_is_json_with_event_and_dimensions(api, caplog):
    client, _ = api
    with caplog.at_level(logging.INFO, logger="documents"):
        put(client, PAGE_1)
    record = next(r for r in caplog.records if getattr(r, "event", None) == "ingest.page.saved")
    line = json.loads(JsonFormatter().format(record))
    assert line["event"] == "ingest.page.saved" and line["level"] == "INFO"
    assert line["brandDomain"] == "clara" and line["productId"] == "8123456789"
    assert line["page"] == 1 and line["chunks"] == 1 and line["documentId"] == 1


def test_failure_log_is_an_error_with_the_traceback(api, caplog):
    client, _ = api

    class Broken:
        dimensions = 8

        async def embed(self, texts):
            raise RuntimeError("OpenAI down")

    app.dependency_overrides[embedder_dependency] = lambda: Broken()
    with caplog.at_level(logging.INFO, logger="documents"), pytest.raises(RuntimeError):
        put(client, PAGE_1)
    record = next(r for r in caplog.records if getattr(r, "event", None) == "ingest.embedding.failed")
    line = json.loads(JsonFormatter().format(record))
    assert line["level"] == "ERROR" and "OpenAI down" in line["exception"] and line["productId"] == "8123456789"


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
def test_postgres_store():
    en = DocumentRef("clara", "p1", "en.pdf")
    ar = DocumentRef("clara", "p1", "ar.pdf")

    def chunk(page, i, content, dims=1536):
        return NewChunk(page, i, content, [0.1] * dims)

    async def run():
        import asyncpg

        # Run the migration on a plain connection first: the store's pool needs the vector type to exist.
        conn = await asyncpg.connect(PG_URL)
        try:
            await conn.execute("DROP TABLE IF EXISTS chunks, documents, products, brands CASCADE")
            with open("migrations/001_schema.sql") as f:
                await conn.execute(f.read())
        finally:
            await conn.close()
        store = PostgresDocumentStore(PG_URL)
        pool = await store._get_pool()

        async def pages(ref):
            rows = await pool.fetch(
                """SELECT c.page, c.content FROM chunks c JOIN documents d ON d.id = c.document_id
                   WHERE d.original_content_key = $1 ORDER BY c.page, c.chunk_index""", ref.original_content_key)
            return [(r["page"], r["content"]) for r in rows]

        try:
            first = await store.replace_page(en, "en", 1, [chunk(1, 0, "en 1a"), chunk(1, 1, "en 1b")])
            await store.replace_page(en, "en", 2, [chunk(2, 0, "en 2")])
            second = await store.replace_page(ar, "ar", 1, [chunk(1, 0, "ar 1")])
            assert first.replaced == 0 and second.document_id != first.document_id
            # One brand and one product row, shared by both documents.
            assert await pool.fetchval("SELECT COUNT(*) FROM brands") == 1
            assert await pool.fetchval("SELECT COUNT(*) FROM products") == 1

            # A bad row (wrong vector size) fails the insert: the page's delete is rolled back too.
            with pytest.raises(Exception):
                await store.replace_page(en, "en", 1, [chunk(1, 0, "new"), chunk(1, 1, "bad", dims=3)])
            assert await pages(en) == [(1, "en 1a"), (1, "en 1b"), (2, "en 2")]
            # The database refuses a repeated page + chunk_index in one document.
            with pytest.raises(Exception):
                await store.replace_page(en, "en", 1, [chunk(1, 0, "x"), chunk(1, 0, "y")])
            assert await pages(en) == [(1, "en 1a"), (1, "en 1b"), (2, "en 2")]

            assert (await store.replace_page(en, "en", 1, [chunk(1, 0, "en 1 new")])).replaced == 2
            assert await pages(en) == [(1, "en 1 new"), (2, "en 2")]

            docs = await store.list_documents("clara", "p1")
            assert [(d.original_content_key, d.language, d.pages, d.last_page, d.chunks) for d in docs] == [
                ("en.pdf", "en", 2, 2, 2), ("ar.pdf", "ar", 1, 1, 1)]
            assert [d.original_content_key for d in await store.list_documents("clara", "p1", "ar.pdf")] == ["ar.pdf"]

            assert await store.delete_document(en) == (first.document_id, 2)
            assert await store.delete_document(en) is None
            assert await pages(ar) == [(1, "ar 1")]
            assert await pool.fetchval("SELECT COUNT(*) FROM chunks") == 1
        finally:
            await store.close()

    asyncio.run(run())


# --- logging gaps closed on 28 Dec ------------------------------------------------------------------------------

def _lines(caplog, event):
    return [json.loads(JsonFormatter().format(r)) for r in caplog.records if getattr(r, "event", None) == event]


def test_invalid_request_is_logged_with_brand_and_product_but_not_the_values(api, caplog):
    client, _ = api
    with caplog.at_level(logging.INFO):
        response = put(client, {**PAGE_1, "page": 0, "content": "SECRET TEXT"})
    assert response.status_code == 422
    (line,) = _lines(caplog, "request.invalid")
    assert line["level"] == "WARNING" and line["path"] == "/documents/pages" and line["method"] == "PUT"
    assert line["brandDomain"] == "clara" and line["productId"] == "8123456789"
    assert line["problems"][0]["field"] == "body.page"
    assert "SECRET TEXT" not in json.dumps(line)


def test_invalid_chat_request_is_logged_too(api, caplog):
    client, _ = api
    with caplog.at_level(logging.INFO):
        response = client.post("/chat", json={"brandDomain": "clara", "productId": "1", "sessionId": "s",
                                              "language": "fr", "message": "hello"})
    assert response.status_code == 422
    (line,) = _lines(caplog, "request.invalid")
    assert line["path"] == "/chat" and line["brandDomain"] == "clara" and line["productId"] == "1"


def test_get_documents_is_logged(api, caplog):
    client, _ = api
    put(client, PAGE_1)
    with caplog.at_level(logging.INFO):
        get(client)
    (line,) = _lines(caplog, "documents.listed")
    assert line["brandDomain"] == "clara" and line["productId"] == "8123456789" and line["documents"] == 1


@pytest.mark.parametrize("call", ["put", "get", "delete"])
def test_rejected_key_warning_has_brand_and_product(api, caplog, call):
    client, _ = api
    bad = {"X-Api-Key": "wrong"}
    with caplog.at_level(logging.INFO):
        if call == "put":
            assert put(client, PAGE_1, headers=bad).status_code == 401
        elif call == "get":
            assert client.get("/documents", params=WHERE, headers=bad).status_code == 401
        else:
            assert client.delete("/documents", params=WHERE, headers=bad).status_code == 401
    (line,) = _lines(caplog, "auth.rejected")
    assert line["level"] == "WARNING" and line["brandDomain"] == "clara" and line["productId"] == "8123456789"


def test_request_id_is_on_every_line_of_a_request_and_in_the_response(api, caplog):
    client, _ = api
    with caplog.at_level(logging.DEBUG, logger="documents"):
        response = put(client, PAGE_1, headers={**H, "X-Request-Id": "n8n-run-42"})
    assert response.headers["x-request-id"] == "n8n-run-42"
    ids = {json.loads(JsonFormatter().format(r))["requestId"] for r in caplog.records if getattr(r, "event", None)}
    assert ids == {"n8n-run-42"}

    response = put(client, PAGE_2)
    assert len(response.headers["x-request-id"]) == 32  # a new one when the caller sends none


def test_request_id_reaches_the_streamed_chat_turn_line(api, caplog):
    client, _ = api
    with caplog.at_level(logging.INFO, logger="chat"):
        response = client.post("/chat", headers={"X-Request-Id": "chat-1"},
                               json={"brandDomain": "clara", "productId": "1", "sessionId": "s",
                                     "language": "en", "message": "hello"})
    assert response.headers["x-request-id"] == "chat-1"
    (line,) = _lines(caplog, "chat.turn.done")
    assert line["requestId"] == "chat-1"
