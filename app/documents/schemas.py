"""The contract for POST /manuals/ingest: one page per request.

n8n prepares each page (text plus image descriptions) and sends the pages one by one, so each request stays small
and quick, and a failure only needs that page re-sent.
"""

from typing import Literal

from pydantic import BaseModel, Field, model_validator


class IngestRequest(BaseModel):
    brandDomain: str = Field(min_length=1, max_length=255)
    productId: str = Field(min_length=1, max_length=64)
    language: Literal["en", "ar"]
    # Where the original document is stored (its S3 key), kept with every passage as its source.
    # Not tied to one format: the original may be a PDF or something else.
    originalContentKey: str = Field(min_length=1, max_length=1024)
    page: int = Field(ge=1)
    # Total pages in the document. Passages on pages above this (left from an older, longer version) are removed.
    pageCount: int = Field(ge=1, le=5000)
    # The page's text and its image descriptions. A blank page is allowed: it just clears that page.
    content: str = Field(max_length=100_000)

    @model_validator(mode="after")
    def page_within_count(self) -> "IngestRequest":
        if self.page > self.pageCount:
            raise ValueError("page must not be greater than pageCount")
        return self


class IngestResponse(BaseModel):
    page: int
    chunks: int  # passages saved for this page
    replaced: int  # passages removed: this page's old ones, plus any from an older document or beyond pageCount
