"""The chat service: one question in, one streamed answer out.

POST /chat   streams the answer as Server-Sent Events:
               data: {"delta": "text piece"}      (many)
               event: done  data: {}              (once, at the end)
               event: error data: {"message": ...} (instead of done, if the model fails)
PUT    /documents/pages  n8n sends one prepared page of a document (app/documents/api.py).
GET    /documents        a product's stored documents and their pages, for n8n.
DELETE /documents        removes one document and its passages; n8n decides when.
GET  /health for the load balancer's health check.
"""

import json
import logging
import time
from collections.abc import AsyncIterator

from fastapi import Depends, FastAPI, Request
from fastapi.exception_handlers import request_validation_exception_handler
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse

from app.documents.api import router as documents_router
from app.logs import Event, RequestIdMiddleware, log_event, setup_logging
from app.prompt import build_messages
from app.providers import ModelAdapter, Usage, get_adapter
from app.providers.fake import FakeAdapter
from app.schemas import ChatRequest
from app.sessions import SessionStore, create_session_store
from app.settings import Settings, get_settings

logger = logging.getLogger("chat")
setup_logging(get_settings().log_level)

app = FastAPI(title="KC chat service")
app.include_router(documents_router)
app.add_middleware(RequestIdMiddleware)


def _brand_and_product(request: Request, body) -> dict:
    """brandDomain and productId from the JSON body or the query, when the caller sent them."""
    source = body if isinstance(body, dict) else request.query_params
    return {"brandDomain": source.get("brandDomain"), "productId": source.get("productId")}


@app.exception_handler(RequestValidationError)
async def log_invalid_request(request: Request, exc: RequestValidationError):
    # Field names and reasons only: the values themselves (for example a shopper's message) stay out of the logs.
    problems = [{"field": ".".join(str(p) for p in e.get("loc", [])), "reason": e.get("msg")} for e in exc.errors()]
    log_event(logger, logging.WARNING, Event.REQUEST_INVALID, "Request rejected: invalid fields",
              method=request.method, path=request.url.path, problems=problems,
              **_brand_and_product(request, exc.body))
    return await request_validation_exception_handler(request, exc)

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
        failed = False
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
            failed = True
            log_event(logger, logging.ERROR, Event.CHAT_TURN_FAILED, "Model stream failed", exc_info=True,
                      brandDomain=request.brandDomain, productId=request.productId, sessionId=request.sessionId,
                      model=usage.model)
            yield _sse({"message": "Sorry, something went wrong. Please try again."}, event="error")
        finally:
            # POC step 9 writes this to Postgres; for now it goes to the logs.
            if not failed:
                log_event(
                    logger, logging.INFO, Event.CHAT_TURN_DONE, "Chat turn answered",
                    brandDomain=request.brandDomain, productId=request.productId, sessionId=request.sessionId,
                    language=request.language, historyTurns=len(session.messages) // 2, model=usage.model,
                    firstTokenMs=first_token_ms, totalMs=round((time.perf_counter() - started) * 1000),
                    inputTokens=usage.input_tokens, outputTokens=usage.output_tokens,
                )

    # X-Accel-Buffering and no-cache stop proxies from holding the stream back.
    return StreamingResponse(
        events(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )
