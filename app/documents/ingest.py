"""POST /manuals/ingest: n8n sends one prepared page per request; the service splits, embeds and saves it."""

import hmac
import logging

from fastapi import APIRouter, Depends, Header, HTTPException

from app.documents.chunking import split_page
from app.documents.embeddings import Embedder, create_embedder
from app.documents.schemas import IngestRequest, IngestResponse
from app.documents.stores import ChunkStore, StoredChunk, create_chunk_store
from app.settings import Settings, get_settings

logger = logging.getLogger("documents")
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
    brand, product, source, page = request.brandDomain, request.productId, request.originalContentKey, request.page
    logger.debug("ingest received brand=%s product=%s source=%s page=%s/%s chars=%s",
                 brand, product, source, page, request.pageCount, len(request.content))

    chunks = split_page(page, request.content) if request.content.strip() else []
    logger.debug("ingest split brand=%s product=%s page=%s chunks=%s", brand, product, page, len(chunks))

    # Embed before touching the database: if the embedding call fails, the page stays as it was.
    try:
        vectors = await embedder.embed([c.content for c in chunks]) if chunks else []
    except Exception:
        logger.exception("ingest failed: embedding brand=%s product=%s source=%s page=%s chunks=%s",
                         brand, product, source, page, len(chunks))
        raise
    rows = [
        StoredChunk(brand, product, source, c.page, c.chunk_index, request.language, c.content, v)
        for c, v in zip(chunks, vectors, strict=True)
    ]
    try:
        replaced = await store.replace_page(brand, product, source, page, request.pageCount, rows)
    except Exception:
        logger.exception("ingest failed: saving brand=%s product=%s source=%s page=%s chunks=%s",
                         brand, product, source, page, len(rows))
        raise

    logger.info("ingest done brand=%s product=%s source=%s page=%s/%s chunks=%s replaced=%s",
                brand, product, source, page, request.pageCount, len(rows), replaced)
    return IngestResponse(page=page, chunks=len(rows), replaced=replaced)
