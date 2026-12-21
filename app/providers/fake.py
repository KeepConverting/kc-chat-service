"""POC step 1: a canned answer, streamed word by word. No model and no API key needed."""

import asyncio
from collections.abc import AsyncIterator

from .base import ChatMessage, Usage

FAKE_ANSWERS = {
    "en": "This is a test answer from the chat service. When the real model is connected, "
    "it will answer from the product manual and reviews.",
    "ar": "هذه إجابة تجريبية من خدمة الدردشة. عند ربط النموذج الحقيقي، ستأتي الإجابة من دليل المنتج والمراجعات.",
}


class FakeAdapter:
    name = "fake"

    def __init__(self, delay_seconds: float = 0.05, language: str = "en"):
        self.delay_seconds = delay_seconds
        self.language = language

    async def stream(self, messages: list[ChatMessage], usage: Usage) -> AsyncIterator[str]:
        words = FAKE_ANSWERS.get(self.language, FAKE_ANSWERS["en"]).split(" ")
        for i, word in enumerate(words):
            await asyncio.sleep(self.delay_seconds)
            yield word if i == 0 else " " + word
        usage.output_tokens = len(words)
