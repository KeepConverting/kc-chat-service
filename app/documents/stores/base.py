"""The interface every document store implements. Only this service talks to the database (decided with Ramy)."""

from dataclasses import dataclass
from datetime import datetime
from typing import Protocol


@dataclass(frozen=True)
class DocumentRef:
    """Names one document: a brand's product plus where the original is stored."""

    brand_domain: str
    product_external_id: str
    original_content_key: str


@dataclass
class NewChunk:
    page: int
    chunk_index: int
    content: str
    embedding: list[float]


@dataclass
class PageResult:
    document_id: int
    replaced: int  # passages that were on this page before


@dataclass
class StoredDocument:
    document_id: int
    original_content_key: str
    kind: str
    language: str
    pages: int
    last_page: int | None
    chunks: int
    updated_at: datetime


class DocumentStore(Protocol):
    async def replace_page(self, ref: DocumentRef, language: str, page: int, chunks: list[NewChunk]) -> PageResult:
        """Create the brand, product and document if needed, then swap this page's passages, in one transaction."""
        ...

    async def list_documents(
        self, brand_domain: str, product_external_id: str, original_content_key: str | None = None
    ) -> list[StoredDocument]:
        """The product's documents (or just one), with how many pages and passages each holds."""
        ...

    async def delete_document(self, ref: DocumentRef) -> tuple[int, int] | None:
        """Delete the document and its passages. Returns (document id, passages deleted), or None if not found."""
        ...
