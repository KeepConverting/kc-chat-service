"""POST /manuals/ingest: n8n sends a manual's prepared pages; the service splits, embeds and saves them."""

import hmac
import logging

from fastapi import APIRouter, Depends, Header, HTTPException

from app.manuals.chunking import split_page
from app.manuals.embeddings import Embedder, create_embedder
from app.manuals.schemas import IngestRequest, IngestResponse
from app.manuals.store import ChunkStore, StoredChunk, create_chunk_store
from app.settings import Settings, get_settings

logger = logging.getLogger("manuals")
router = APIRouter()

_settings = get_settings()
_embedder = create_embedder(_settings)
_store = create_chunk_store(_settings)


def embedder_dependency() -> Embedder:
    return _embedder


def chunk_store_dependency() -> ChunkStore:
    return _store


def require_ingest_key(
    x_api_key: str | None = Header(default=None), settings: Settings = Depends(get_settings)
) -> None:
    keys = settings.ingest_api_key_list
    if not keys:
        # No keys configured means nobody may ingest, rather than everybody.
        raise HTTPException(status_code=503, detail="Ingest is not configured (INGEST_API_KEYS is empty)")
    if not x_api_key or not any(hmac.compare_digest(x_api_key, k) for k in keys):
        raise HTTPException(status_code=401, detail="Missing or invalid X-Api-Key")


@router.post("/manuals/ingest", response_model=IngestResponse, dependencies=[Depends(require_ingest_key)])
async def ingest(
    request: IngestRequest,
    embedder: Embedder = Depends(embedder_dependency),
    store: ChunkStore = Depends(chunk_store_dependency),
) -> IngestResponse:
    pages_with_content = [p for p in request.pages if p.content.strip()]
    if not pages_with_content:
        raise HTTPException(status_code=422, detail="Every page is empty")
    if len({p.page for p in request.pages}) != len(request.pages):
        raise HTTPException(status_code=422, detail="A page number appears more than once")

    chunks = [c for p in sorted(pages_with_content, key=lambda p: p.page) for c in split_page(p.page, p.content)]

    # Embed before touching the database: if the embedding call fails, the previous manual stays untouched.
    vectors = await embedder.embed([c.content for c in chunks])
    rows = [
        StoredChunk(request.brandDomain, request.productId, request.pdfKey, c.page, c.chunk_index,
                    request.language, c.content, v)
        for c, v in zip(chunks, vectors, strict=True)
    ]
    replaced = await store.replace_product(request.brandDomain, request.productId, rows)

    logger.info(
        "ingest brand=%s product=%s source=%s pages=%s chunks=%s replaced=%s",
        request.brandDomain, request.productId, request.pdfKey, len(pages_with_content), len(rows), replaced,
    )
    return IngestResponse(pages=len(pages_with_content), chunks=len(rows), replaced=replaced)
