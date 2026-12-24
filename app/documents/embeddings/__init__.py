"""Embedding adapters. Every provider implements Embedder, so adding one is a small new file."""

from app.settings import Settings

from .base import Embedder
from .fake import FakeEmbedder
from .openai_embedder import OpenAIEmbedder


def create_embedder(settings: Settings) -> Embedder:
    if settings.embedding_provider == "fake":
        return FakeEmbedder(settings.embedding_dimensions)
    if settings.embedding_provider == "openai":
        return OpenAIEmbedder(settings.openai_api_key, settings.embedding_model, settings.embedding_dimensions)
    raise ValueError(f"Unknown EMBEDDING_PROVIDER: {settings.embedding_provider!r}")


__all__ = ["Embedder", "FakeEmbedder", "OpenAIEmbedder", "create_embedder"]
