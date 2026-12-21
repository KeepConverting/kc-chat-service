"""POC step 2: OpenAI, streamed. Tokens are passed on as they arrive from the model."""

from collections.abc import AsyncIterator

from openai import AsyncOpenAI

from .base import ChatMessage, Usage


class OpenAIAdapter:
    name = "openai"

    def __init__(self, api_key: str, model: str, client: AsyncOpenAI | None = None):
        if not api_key and client is None:
            raise ValueError("OPENAI_API_KEY is not set")
        self.model = model
        self.client = client or AsyncOpenAI(api_key=api_key)

    async def stream(self, messages: list[ChatMessage], usage: Usage) -> AsyncIterator[str]:
        response = await self.client.chat.completions.create(
            model=self.model,
            messages=[{"role": m.role, "content": m.content} for m in messages],
            stream=True,
            # The last chunk then carries token counts, for cost logging.
            stream_options={"include_usage": True},
        )
        async for chunk in response:
            if chunk.choices and chunk.choices[0].delta.content:
                yield chunk.choices[0].delta.content
            if chunk.usage:
                usage.input_tokens = chunk.usage.prompt_tokens
                usage.output_tokens = chunk.usage.completion_tokens
