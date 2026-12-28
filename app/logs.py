"""Structured logging: one JSON object per line, so CloudWatch can filter, count and alert on it.

Every log line has:
  event        a stable id for that kind of log line, unique across the service (see Event below).
               Alerts and dashboards key on it, so never rename one; add a new one instead.
  level        DEBUG, INFO, WARNING or ERROR. DEBUG lines are hidden unless LOG_LEVEL=DEBUG.
  message      a short human-readable sentence.
  requestId    the same for every line of one HTTP request, and sent back as the X-Request-Id header.
               A caller (n8n, the gateway) can send its own X-Request-Id to tie its logs to ours.
  brandDomain, productId and other dimensions, as separate fields so they can be searched
               (CloudWatch Logs Insights: `filter event = "ingest.page.failed" and brandDomain = "clara"`).

Use log_event(); don't pass free-text f-strings with the values in them.
"""

import json
import logging
import sys
import uuid
from contextvars import ContextVar
from datetime import datetime, timezone
from enum import Enum

# The id of the HTTP request being handled, added to every log line it produces (see RequestIdMiddleware).
request_id_var: ContextVar[str | None] = ContextVar("request_id", default=None)


class Event(str, Enum):
    # Chat
    CHAT_TURN_DONE = "chat.turn.done"
    CHAT_TURN_FAILED = "chat.turn.failed"
    # Document ingest (n8n)
    INGEST_PAGE_RECEIVED = "ingest.page.received"
    INGEST_PAGE_SPLIT = "ingest.page.split"
    INGEST_PAGE_SAVED = "ingest.page.saved"
    INGEST_EMBEDDING_FAILED = "ingest.embedding.failed"
    INGEST_SAVE_FAILED = "ingest.save.failed"
    DOCUMENTS_LISTED = "documents.listed"
    DOCUMENT_DELETED = "document.deleted"
    DOCUMENT_NOT_FOUND = "document.not_found"
    # Requests
    AUTH_REJECTED = "auth.rejected"
    REQUEST_INVALID = "request.invalid"


class JsonFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        line = {
            "timestamp": datetime.fromtimestamp(record.created, tz=timezone.utc).isoformat(timespec="milliseconds"),
            "level": record.levelname,
            "logger": record.name,
            "event": getattr(record, "event", None),
            "message": record.getMessage(),
            "requestId": getattr(record, "request_id", None) or request_id_var.get(),
            **getattr(record, "dimensions", {}),
        }
        if record.exc_info:
            line["exception"] = self.formatException(record.exc_info)
        return json.dumps(line, ensure_ascii=False, default=str)


def setup_logging(level: str = "INFO") -> None:
    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(JsonFormatter())
    root = logging.getLogger()
    root.handlers[:] = [handler]
    root.setLevel(level.upper())
    # Uvicorn's own lines (startup, errors, requests) go through the same JSON handler.
    for name in ("uvicorn", "uvicorn.error", "uvicorn.access"):
        logging.getLogger(name).handlers[:] = []
        logging.getLogger(name).propagate = True


def log_event(logger: logging.Logger, level: int, event: Event, message: str, *, exc_info: bool = False,
              **dimensions) -> None:
    """Log one structured line. Pass brandDomain and productId whenever they are known."""
    logger.log(level, message, exc_info=exc_info,
               extra={"event": event.value, "request_id": request_id_var.get(),
                      "dimensions": {k: v for k, v in dimensions.items() if v is not None}})


class RequestIdMiddleware:
    """Gives every HTTP request an id (the caller's X-Request-Id, or a new one) for its log lines and response.

    A plain ASGI middleware, so the id also reaches lines logged while an answer is still streaming.
    """

    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":
            return await self.app(scope, receive, send)
        incoming = dict(scope["headers"]).get(b"x-request-id", b"").decode("latin-1")[:100]
        request_id = incoming or uuid.uuid4().hex
        token = request_id_var.set(request_id)

        async def send_with_id(message):
            if message["type"] == "http.response.start":
                message.setdefault("headers", []).append((b"x-request-id", request_id.encode("latin-1")))
            await send(message)

        try:
            await self.app(scope, receive, send_with_id)
        finally:
            request_id_var.reset(token)
