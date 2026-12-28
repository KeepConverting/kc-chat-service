"""Request and response shapes for the document endpoints n8n calls.

PUT    /documents/pages  one prepared page (text plus image descriptions) per request
GET    /documents        what is stored for a product (or one document): pages, passages, language
DELETE /documents        remove one document and all its passages; n8n decides when
"""

from datetime import datetime
from typing import Literal

from pydantic import BaseModel, Field

Language = Literal["en", "ar"]


class PageRequest(BaseModel):
    brandDomain: str = Field(min_length=1, max_length=255)
    productId: str = Field(min_length=1, max_length=64)  # external e-commerce product id
    # Where the original document is stored (its S3 key). Together with brand and product it names the document.
    # Not tied to one format: the original may be a PDF, an image or a Word document.
    originalContentKey: str = Field(min_length=1, max_length=1024)
    # The document's language. Each language version is its own document (its own originalContentKey).
    language: Language
    page: int = Field(ge=1, le=5000)
    # The page's text and image descriptions. A blank page is allowed: it clears that page.
    content: str = Field(max_length=100_000)


class PageResponse(BaseModel):
    documentId: int
    page: int
    chunks: int  # passages saved for this page
    replaced: int  # this page's passages from before, now removed


class DocumentInfo(BaseModel):
    documentId: int
    originalContentKey: str
    kind: str
    language: str
    pages: int  # distinct pages with passages
    lastPage: int | None  # highest page number stored
    chunks: int
    updatedAt: datetime


class DocumentsResponse(BaseModel):
    brandDomain: str
    productId: str
    documents: list[DocumentInfo]


class DeleteResponse(BaseModel):
    documentId: int
    deletedChunks: int
