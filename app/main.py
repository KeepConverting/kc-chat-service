"""The chat service: one question in, one streamed answer out.

POST /chat   streams the answer as Server-Sent Events:
               data: {"delta": "text piece"}      (many)
               event: done  data: {}              (once, at the end)
               event: error data: {"message": ...} (instead of done, if the model fails)
POST /manuals/ingest  n8n sends a document's prepared pages, one per request (app/documents/ingest.py).
GET  /health for the load balancer's health check.
"""

import json
import logging
import time
from collections.abc import AsyncIterator

from fastapi import Depends, FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse

from app.documents.ingest import router as documents_router
from app.prompt import build_messages
from app.providers import ModelAdapter, Usage, get_adapter
from app.providers.fake import FakeAdapter
from app.schemas import ChatRequest
from app.sessions import SessionStore, create_session_store
from app.settings import Settings, get_settings

logger = logging.getLogger("chat")
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")

app = FastAPI(title="KC chat service")
app.include_router(documents_router)

settings = get_settings()
if settings.cors_origin_list:
    app.add_middleware(
        CORSMiddleware, allow_origins=settings.cors_origin_list, allow_methods=["POST"], allow_headers=["*"]
    )


_session_store = create_session_store(settings)


def session_store_dependency() -> SessionStore:
    return _session_store


def adapter_dependency(settings: Settings = Depends(get_settings)) -> ModelAdapter:
    return get_adapter(settings)


def _sse(data: dict, event: str | None = None) -> str:
    prefix = f"event: {event}\n" if event else ""
    return f"{prefix}data: {json.dumps(data, ensure_ascii=False)}\n\n"


@app.get("/health")
async def health() -> dict:
    return {"status": "ok"}


@app.post("/chat")
async def chat(
    request: ChatRequest,
    adapter: ModelAdapter = Depends(adapter_dependency),
    sessions: SessionStore = Depends(session_store_dependency),
) -> StreamingResponse:
    if isinstance(adapter, FakeAdapter):
        adapter.language = request.language
    session = await sessions.load(request.sessionId, request.brandDomain, request.productId)
    messages = build_messages(request, history=session.messages)

    async def events() -> AsyncIterator[str]:
        usage = Usage(model=getattr(adapter, "model", adapter.name))
        started = time.perf_counter()
        first_token_ms = None
        answer: list[str] = []
        try:
            async for piece in adapter.stream(messages, usage):
                if first_token_ms is None:
                    first_token_ms = round((time.perf_counter() - started) * 1000)
                answer.append(piece)
                yield _sse({"delta": piece})
            # Only a complete answer is saved, so a failed turn doesn't leave half an answer in the history.
            await sessions.add_turn(session, request.message, "".join(answer))
            yield _sse({}, event="done")
        except Exception:
            logger.exception("model stream failed session=%s", request.sessionId)
            yield _sse({"message": "Sorry, something went wrong. Please try again."}, event="error")
        finally:
            # POC step 9 writes this to Postgres; for now it goes to the logs.
            logger.info(
                "turn brand=%s product=%s session=%s history_turns=%s model=%s first_token_ms=%s total_ms=%s in=%s out=%s",
                request.brandDomain, request.productId, request.sessionId, len(session.messages) // 2, usage.model, first_token_ms,
                round((time.perf_counter() - started) * 1000), usage.input_tokens, usage.output_tokens,
            )

    # X-Accel-Buffering and no-cache stop proxies from holding the stream back.
    return StreamingResponse(
        events(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )
