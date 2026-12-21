"""The generic interface every model provider implements."""

from collections.abc import AsyncIterator
from dataclasses import dataclass
from typing import Literal, Protocol


@dataclass
class ChatMessage:
    role: Literal["system", "user", "assistant"]
    content: str


@dataclass
class Usage:
    """Token counts for one answer. Filled in when the stream ends; used for cost logging (POC step 9)."""

    model: str
    input_tokens: int = 0
    output_tokens: int = 0


class ModelAdapter(Protocol):
    name: str

    def stream(self, messages: list[ChatMessage], usage: Usage) -> AsyncIterator[str]:
        """Yield the answer as text pieces as soon as the model produces them, and fill `usage` at the end."""
        ...
