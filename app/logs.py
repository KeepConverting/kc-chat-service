"""Structured logging: one JSON object per line, so CloudWatch can filter, count and alert on it.

Every log line has:
  event        a stable id for that kind of log line, unique across the service (see Event below).
               Alerts and dashboards key on it, so never rename one; add a new one instead.
  level        DEBUG, INFO, WARNING or ERROR. DEBUG lines are hidden unless LOG_LEVEL=DEBUG.
  message      a short human-readable sentence.
  brandDomain, productId and other dimensions, as separate fields so they can be searched
               (CloudWatch Logs Insights: `filter event = "ingest.page.failed" and brandDomain = "clara"`).

Use log_event(); don't pass free-text f-strings with the values in them.
"""

import json
import logging
import sys
from datetime import datetime, timezone
from enum import Enum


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
    DOCUMENT_DELETED = "document.deleted"
    DOCUMENT_NOT_FOUND = "document.not_found"
    # Auth
    AUTH_REJECTED = "auth.rejected"


class JsonFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        line = {
            "timestamp": datetime.fromtimestamp(record.created, tz=timezone.utc).isoformat(timespec="milliseconds"),
            "level": record.levelname,
            "logger": record.name,
            "event": getattr(record, "event", None),
            "message": record.getMessage(),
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
               extra={"event": event.value, "dimensions": {k: v for k, v in dimensions.items() if v is not None}})
