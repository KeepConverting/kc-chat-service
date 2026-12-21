import asyncio

import fakeredis
import pytest
from fastapi.testclient import TestClient

from app.main import adapter_dependency, app, session_store_dependency
from app.providers import ChatMessage
from app.sessions import KEY_PREFIX, InMemorySessionStore, RedisSessionStore

REQUEST = {"brandDomain": "b", "productId": "p1", "sessionId": "s1", "language": "en", "message": "First question"}


class EchoAdapter:
    """Answers with how many messages it received, and keeps what it was sent."""

    name = "echo"

    def __init__(self):
        self.calls: list[list[ChatMessage]] = []

    async def stream(self, messages, usage):
        self.calls.append(messages)
        yield f"answer {len(self.calls)}"


@pytest.fixture(params=["memory", "redis"])
def store(request):
    if request.param == "memory":
        return InMemorySessionStore(ttl_seconds=1800, max_turns=10)
    return RedisSessionStore(fakeredis.FakeAsyncRedis(decode_responses=True), ttl_seconds=1800, max_turns=10)


@pytest.fixture
def setup(store):
    adapter = EchoAdapter()
    app.dependency_overrides[adapter_dependency] = lambda: adapter
    app.dependency_overrides[session_store_dependency] = lambda: store
    yield TestClient(app), adapter
    app.dependency_overrides.clear()


def test_follow_up_sees_earlier_turns(setup):
    client, adapter = setup
    client.post("/chat", json=REQUEST)
    client.post("/chat", json={**REQUEST, "message": "Follow-up"})
    second = adapter.calls[1]
    assert [(m.role, m.content) for m in second[1:]] == [
        ("user", "First question"), ("assistant", "answer 1"), ("user", "Follow-up"),
    ]


def test_sessions_are_separate(setup):
    client, adapter = setup
    client.post("/chat", json=REQUEST)
    client.post("/chat", json={**REQUEST, "sessionId": "s2", "message": "Other shopper"})
    assert len(adapter.calls[1]) == 2  # system + question, no history


def test_new_product_starts_a_new_conversation(setup):
    client, adapter = setup
    client.post("/chat", json=REQUEST)
    client.post("/chat", json={**REQUEST, "productId": "p2", "message": "About p2"})
    assert len(adapter.calls[1]) == 2


def test_failed_answer_is_not_saved(store):
    class Broken:
        name = "broken"

        async def stream(self, messages, usage):
            yield "half"
            raise RuntimeError("down")

    app.dependency_overrides[adapter_dependency] = lambda: Broken()
    app.dependency_overrides[session_store_dependency] = lambda: store
    try:
        TestClient(app).post("/chat", json=REQUEST)
    finally:
        app.dependency_overrides.clear()
    session = asyncio.run(store.load("s1", "b", "p1"))
    assert session.messages == []


def test_only_last_turns_are_kept():
    store = InMemorySessionStore(ttl_seconds=1800, max_turns=2)

    async def run():
        session = await store.load("s", "b", "p")
        for i in range(5):
            await store.add_turn(session, f"q{i}", f"a{i}")
        return await store.load("s", "b", "p")

    session = asyncio.run(run())
    assert [m.content for m in session.messages] == ["q3", "a3", "q4", "a4"]


def test_redis_session_expires_after_ttl():
    redis = fakeredis.FakeAsyncRedis(decode_responses=True)
    store = RedisSessionStore(redis, ttl_seconds=1800, max_turns=10)

    async def run():
        session = await store.load("s", "b", "p")
        await store.add_turn(session, "q", "a")
        return await redis.ttl(KEY_PREFIX + "s")

    assert 1790 <= asyncio.run(run()) <= 1800


def test_in_memory_session_expires(monkeypatch):
    store = InMemorySessionStore(ttl_seconds=10, max_turns=10)
    now = [1000.0]
    monkeypatch.setattr("app.sessions.time.monotonic", lambda: now[0])

    async def run():
        session = await store.load("s", "b", "p")
        await store.add_turn(session, "q", "a")
        now[0] += 11
        return await store.load("s", "b", "p")

    assert asyncio.run(run()).messages == []
