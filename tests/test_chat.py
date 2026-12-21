import json
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

from app.main import adapter_dependency, app, session_store_dependency
from app.sessions import InMemorySessionStore
from app.providers.fake import FakeAdapter
from app.providers.openai_adapter import OpenAIAdapter

REQUEST = {
    "brandDomain": "test-brand",
    "productId": "8123456789",
    "sessionId": "abc",
    "language": "en",
    "message": "Is this waterproof?",
}


def parse_sse(text: str) -> list[tuple[str | None, dict]]:
    events = []
    for block in text.strip().split("\n\n"):
        event, data = None, None
        for line in block.split("\n"):
            if line.startswith("event: "):
                event = line[7:]
            elif line.startswith("data: "):
                data = json.loads(line[6:])
        events.append((event, data))
    return events


@pytest.fixture
def client():
    app.dependency_overrides[adapter_dependency] = lambda: FakeAdapter(delay_seconds=0)
    store = InMemorySessionStore(ttl_seconds=1800, max_turns=10)
    app.dependency_overrides[session_store_dependency] = lambda: store
    yield TestClient(app)
    app.dependency_overrides.clear()


def test_health(client):
    assert client.get("/health").json() == {"status": "ok"}


def test_fake_answer_streams_piece_by_piece(client):
    response = client.post("/chat", json=REQUEST)
    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/event-stream")
    events = parse_sse(response.text)
    deltas = [d["delta"] for e, d in events if e is None]
    assert len(deltas) > 5
    assert "".join(deltas).startswith("This is a test answer")
    assert events[-1] == ("done", {})


def test_arabic_fake_answer(client):
    events = parse_sse(client.post("/chat", json={**REQUEST, "language": "ar"}).text)
    assert "".join(d["delta"] for e, d in events if e is None).startswith("هذه إجابة")


@pytest.mark.parametrize("field", ["brandDomain", "productId", "sessionId", "language", "message"])
def test_missing_field_is_rejected(client, field):
    body = {k: v for k, v in REQUEST.items() if k != field}
    assert client.post("/chat", json=body).status_code == 422


def test_unsupported_language_is_rejected(client):
    assert client.post("/chat", json={**REQUEST, "language": "fr"}).status_code == 422


def test_model_failure_sends_error_event(client):
    class Broken:
        name = "broken"

        async def stream(self, messages, usage):
            yield "Hello"
            raise RuntimeError("provider down")

    app.dependency_overrides[adapter_dependency] = lambda: Broken()
    events = parse_sse(client.post("/chat", json=REQUEST).text)
    assert events[0] == (None, {"delta": "Hello"})
    assert events[-1][0] == "error"


def test_openai_adapter_passes_tokens_through_and_records_usage():
    def chunk(content=None, usage=None):
        choices = [SimpleNamespace(delta=SimpleNamespace(content=content))] if content is not None else []
        return SimpleNamespace(choices=choices, usage=usage)

    class FakeStream:
        def __init__(self, chunks):
            self.chunks = iter(chunks)

        def __aiter__(self):
            return self

        async def __anext__(self):
            try:
                return next(self.chunks)
            except StopIteration:
                raise StopAsyncIteration

    captured = {}

    async def create(**kwargs):
        captured.update(kwargs)
        return FakeStream([
            chunk("It is "), chunk("waterproof."),
            chunk(usage=SimpleNamespace(prompt_tokens=42, completion_tokens=5)),
        ])

    fake_client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
    adapter = OpenAIAdapter(api_key="", model="gpt-test", client=fake_client)
    app.dependency_overrides[adapter_dependency] = lambda: adapter
    try:
        events = parse_sse(TestClient(app).post("/chat", json=REQUEST).text)
    finally:
        app.dependency_overrides.clear()

    assert "".join(d["delta"] for e, d in events if e is None) == "It is waterproof."
    assert captured["stream"] is True and captured["model"] == "gpt-test"
    assert captured["messages"][-1] == {"role": "user", "content": "Is this waterproof?"}
