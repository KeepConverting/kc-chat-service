"""Model adapters. Every provider implements ModelAdapter, so adding one is a small new file."""

from app.settings import Settings

from .base import ChatMessage, ModelAdapter, Usage
from .fake import FakeAdapter


def get_adapter(settings: Settings) -> ModelAdapter:
    if settings.model_provider == "fake":
        return FakeAdapter()
    if settings.model_provider == "openai":
        from .openai_adapter import OpenAIAdapter

        return OpenAIAdapter(api_key=settings.openai_api_key, model=settings.openai_model)
    raise ValueError(f"Unknown MODEL_PROVIDER: {settings.model_provider!r}")


__all__ = ["ChatMessage", "ModelAdapter", "Usage", "get_adapter"]
