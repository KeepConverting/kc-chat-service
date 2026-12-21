"""Builds the messages sent to the model. The full template (rules, product data, chunks) comes in POC step 8."""

from app.providers import ChatMessage
from app.schemas import ChatRequest

SYSTEM_PROMPT = (
    "You are a shopping assistant on a product page. Answer the shopper's question about this product "
    "briefly and helpfully. Answer in {language_name}. If you do not know, say so; do not invent facts."
)

LANGUAGE_NAMES = {"en": "English", "ar": "Arabic"}


def build_messages(request: ChatRequest, history: list[ChatMessage] | None = None) -> list[ChatMessage]:
    system = SYSTEM_PROMPT.format(language_name=LANGUAGE_NAMES[request.language])
    return [ChatMessage("system", system), *(history or []), ChatMessage("user", request.message)]
