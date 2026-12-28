"""Where documents and their passages are saved. Every store implements DocumentStore."""

from app.settings import Settings

from .base import DocumentRef, DocumentStore, NewChunk, PageResult, StoredDocument
from .in_memory import InMemoryDocumentStore
from .postgres import PostgresDocumentStore


def create_document_store(settings: Settings) -> DocumentStore:
    if settings.database_url:
        return PostgresDocumentStore(settings.database_url)
    return InMemoryDocumentStore()


__all__ = ["DocumentRef", "DocumentStore", "InMemoryDocumentStore", "NewChunk", "PageResult",
           "PostgresDocumentStore", "StoredDocument", "create_document_store"]
