"""Session store (POC step 3): the live conversation, keyed by the sessionId the front-end sends.

Each session keeps the last N turns (one turn = the shopper's question + the answer) and expires
SESSION_TTL_SECONDS after the last message. A session belongs to one product: if the same sessionId
arrives with another product, the conversation starts again.

Redis (ElastiCache) on AWS; an in-memory store when REDIS_URL is empty, for local runs and tests.
Later: a summary of turns older than the last N (plan tab "3. Chat service and sessions").
"""

import json
import time
from dataclasses import asdict, dataclass, field
from typing import Protocol

from app.providers import ChatMessage
from app.settings import Settings

KEY_PREFIX = "chat:session:"


@dataclass
class Session:
    session_id: str
    brand_domain: str
    product_id: str
    messages: list[ChatMessage] = field(default_factory=list)

    def belongs_to(self, brand_domain: str, product_id: str) -> bool:
        return self.brand_domain == brand_domain and self.product_id == product_id

    def to_json(self) -> str:
        return json.dumps(
            {"brandDomain": self.brand_domain, "productId": self.product_id,
             "messages": [asdict(m) for m in self.messages]},
            ensure_ascii=False,
        )

    @classmethod
    def from_json(cls, session_id: str, raw: str) -> "Session":
        data = json.loads(raw)
        return cls(session_id, data["brandDomain"], data["productId"],
                   [ChatMessage(m["role"], m["content"]) for m in data["messages"]])


class SessionStore(Protocol):
    async def load(self, session_id: str, brand_domain: str, product_id: str) -> Session: ...

    async def add_turn(self, session: Session, question: str, answer: str) -> None: ...


class _BaseStore:
    def __init__(self, ttl_seconds: int, max_turns: int):
        self.ttl_seconds = ttl_seconds
        self.max_turns = max_turns

    async def _get(self, key: str) -> str | None:
        raise NotImplementedError

    async def _set(self, key: str, value: str) -> None:
        raise NotImplementedError

    async def load(self, session_id: str, brand_domain: str, product_id: str) -> Session:
        raw = await self._get(KEY_PREFIX + session_id)
        if raw:
            session = Session.from_json(session_id, raw)
            if session.belongs_to(brand_domain, product_id):
                return session
        return Session(session_id, brand_domain, product_id)

    async def add_turn(self, session: Session, question: str, answer: str) -> None:
        session.messages += [ChatMessage("user", question), ChatMessage("assistant", answer)]
        session.messages = session.messages[-2 * self.max_turns:]
        await self._set(KEY_PREFIX + session.session_id, session.to_json())


class RedisSessionStore(_BaseStore):
    def __init__(self, redis, ttl_seconds: int, max_turns: int):
        super().__init__(ttl_seconds, max_turns)
        self.redis = redis

    async def _get(self, key: str) -> str | None:
        return await self.redis.get(key)

    async def _set(self, key: str, value: str) -> None:
        # Setting with ex= resets the 30 minutes on every message.
        await self.redis.set(key, value, ex=self.ttl_seconds)


class InMemorySessionStore(_BaseStore):
    def __init__(self, ttl_seconds: int, max_turns: int):
        super().__init__(ttl_seconds, max_turns)
        self._data: dict[str, tuple[float, str]] = {}

    async def _get(self, key: str) -> str | None:
        item = self._data.get(key)
        if item is None or item[0] < time.monotonic():
            self._data.pop(key, None)
            return None
        return item[1]

    async def _set(self, key: str, value: str) -> None:
        self._data[key] = (time.monotonic() + self.ttl_seconds, value)


def create_session_store(settings: Settings) -> SessionStore:
    if settings.redis_url:
        from redis.asyncio import Redis

        return RedisSessionStore(Redis.from_url(settings.redis_url, decode_responses=True),
                                 settings.session_ttl_seconds, settings.session_max_turns)
    return InMemorySessionStore(settings.session_ttl_seconds, settings.session_max_turns)
