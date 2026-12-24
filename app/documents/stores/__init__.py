"""Where passages are saved. Every store implements ChunkStore, so adding one is a small new file."""

from app.settings import Settings

from .base import ChunkStore, StoredChunk
from .in_memory import InMemoryChunkStore
from .postgres import PostgresChunkStore


def create_chunk_store(settings: Settings) -> ChunkStore:
    if settings.database_url:
        return PostgresChunkStore(settings.database_url)
    return InMemoryChunkStore()


__all__ = ["ChunkStore", "InMemoryChunkStore", "PostgresChunkStore", "StoredChunk", "create_chunk_store"]
