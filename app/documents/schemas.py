"""The contract for POST /manuals/ingest. n8n prepares the pages (text plus image descriptions) and sends them here."""

from typing import Literal

from pydantic import BaseModel, Field


class IngestPage(BaseModel):
    page: int = Field(ge=1)
    # The page's text and its image descriptions, as prepared by n8n. Blank pages are skipped.
    content: str = Field(max_length=100_000)


class IngestRequest(BaseModel):
    brandDomain: str = Field(min_length=1, max_length=255)
    productId: str = Field(min_length=1, max_length=64)
    language: Literal["en", "ar"]
    # Where the original document is stored (its S3 key), kept with every passage as its source.
    # Not tied to one format: the original may be a PDF or something else.
    originalContentKey: str = Field(min_length=1, max_length=1024)
    pages: list[IngestPage] = Field(min_length=1, max_length=2000)


class IngestResponse(BaseModel):
    pages: int  # pages that had content
    chunks: int  # passages saved
    replaced: int  # passages from the previous ingest that were removed
