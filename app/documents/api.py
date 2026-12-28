"""The document endpoints n8n calls. Only this service talks to the database; n8n never connects to it.

PUT    /documents/pages  one prepared page: split, embed, then replace that page's passages in one transaction
GET    /documents        a product's stored documents, or one (originalContentKey), with page and passage counts
DELETE /documents        remove one document and all its passages

All three need the X-Api-Key header (INGEST_API_KEYS).
"""

import hmac
import logging

from fastapi import APIRouter, Depends, Header, HTTPException, Query, Request

from app.documents.chunking import split_page
from app.documents.embeddings import Embedder, create_embedder
from app.documents.schemas import DeleteResponse, DocumentInfo, DocumentsResponse, PageRequest, PageResponse
from app.documents.stores import DocumentRef, DocumentStore, NewChunk, create_document_store
from app.logs import Event, log_event
from app.settings import Settings, get_settings

logger = logging.getLogger("documents")

_settings = get_settings()
_embedder = create_embedder(_settings)
_store = create_document_store(_settings)


def embedder_dependency() -> Embedder:
    return _embedder


def document_store_dependency() -> DocumentStore:
    return _store


async def _brand_and_product(request: Request) -> dict:
    """brandDomain and productId from the query or the JSON body, for log lines written before validation."""
    found = {"brandDomain": request.query_params.get("brandDomain"), "productId": request.query_params.get("productId")}
    if request.method in ("PUT", "POST") and not all(found.values()):
        try:
            body = await request.json()  # Starlette keeps the body, so the endpoint can still read it
        except Exception:
            body = None
        if isinstance(body, dict):
            found = {k: v if isinstance(v, str) else None for k, v in
                     (("brandDomain", body.get("brandDomain")), ("productId", body.get("productId")))}
    return found


async def require_ingest_key(
    request: Request, x_api_key: str | None = Header(default=None), settings: Settings = Depends(get_settings)
) -> None:
    keys = settings.ingest_api_key_list
    if not keys:
        # No keys configured means nobody may call, rather than everybody.
        raise HTTPException(status_code=503, detail="Document API is not configured (INGEST_API_KEYS is empty)")
    if not x_api_key or not any(hmac.compare_digest(x_api_key, k) for k in keys):
        log_event(logger, logging.WARNING, Event.AUTH_REJECTED, "Document API call with a missing or wrong key",
                  hasKey=bool(x_api_key), method=request.method, path=request.url.path,
                  **await _brand_and_product(request))
        raise HTTPException(status_code=401, detail="Missing or invalid X-Api-Key")


router = APIRouter(prefix="/documents", dependencies=[Depends(require_ingest_key)])


@router.put("/pages", response_model=PageResponse)
async def put_page(
    request: PageRequest,
    embedder: Embedder = Depends(embedder_dependency),
    store: DocumentStore = Depends(document_store_dependency),
) -> PageResponse:
    ref = DocumentRef(request.brandDomain, request.productId, request.originalContentKey)
    dims = {"brandDomain": ref.brand_domain, "productId": ref.product_external_id,
            "originalContentKey": ref.original_content_key, "page": request.page}
    log_event(logger, logging.DEBUG, Event.INGEST_PAGE_RECEIVED, "Page received", chars=len(request.content), **dims)

    pieces = split_page(request.page, request.content) if request.content.strip() else []
    log_event(logger, logging.DEBUG, Event.INGEST_PAGE_SPLIT, "Page split into passages", chunks=len(pieces), **dims)

    # Embed before touching the database: if the embedding call fails, the page stays as it was.
    try:
        vectors = await embedder.embed([p.content for p in pieces]) if pieces else []
    except Exception:
        log_event(logger, logging.ERROR, Event.INGEST_EMBEDDING_FAILED, "Embedding the page failed", exc_info=True,
                  chunks=len(pieces), **dims)
        raise
    chunks = [NewChunk(p.page, p.chunk_index, p.content, v) for p, v in zip(pieces, vectors, strict=True)]

    try:
        result = await store.replace_page(ref, request.language, request.page, chunks)
    except Exception:
        log_event(logger, logging.ERROR, Event.INGEST_SAVE_FAILED, "Saving the page failed", exc_info=True,
                  chunks=len(chunks), **dims)
        raise

    log_event(logger, logging.INFO, Event.INGEST_PAGE_SAVED, "Page saved", documentId=result.document_id,
              language=request.language, chunks=len(chunks), replaced=result.replaced, **dims)
    return PageResponse(documentId=result.document_id, page=request.page, chunks=len(chunks),
                        replaced=result.replaced)


@router.get("", response_model=DocumentsResponse)
async def get_documents(
    brandDomain: str = Query(min_length=1),
    productId: str = Query(min_length=1),
    originalContentKey: str | None = Query(default=None, min_length=1),
    store: DocumentStore = Depends(document_store_dependency),
) -> DocumentsResponse:
    docs = await store.list_documents(brandDomain, productId, originalContentKey)
    log_event(logger, logging.INFO, Event.DOCUMENTS_LISTED, "Stored documents looked up", brandDomain=brandDomain,
              productId=productId, originalContentKey=originalContentKey, documents=len(docs))
    return DocumentsResponse(
        brandDomain=brandDomain, productId=productId,
        documents=[DocumentInfo(documentId=d.document_id, originalContentKey=d.original_content_key, kind=d.kind,
                                language=d.language, pages=d.pages, lastPage=d.last_page, chunks=d.chunks,
                                updatedAt=d.updated_at) for d in docs],
    )


@router.delete("", response_model=DeleteResponse)
async def delete_document(
    brandDomain: str = Query(min_length=1),
    productId: str = Query(min_length=1),
    originalContentKey: str = Query(min_length=1),
    store: DocumentStore = Depends(document_store_dependency),
) -> DeleteResponse:
    ref = DocumentRef(brandDomain, productId, originalContentKey)
    dims = {"brandDomain": brandDomain, "productId": productId, "originalContentKey": originalContentKey}
    result = await store.delete_document(ref)
    if result is None:
        log_event(logger, logging.WARNING, Event.DOCUMENT_NOT_FOUND, "Delete asked for a document that isn't stored",
                  **dims)
        raise HTTPException(status_code=404, detail="Document not found")
    document_id, deleted = result
    log_event(logger, logging.INFO, Event.DOCUMENT_DELETED, "Document deleted", documentId=document_id,
              deletedChunks=deleted, **dims)
    return DeleteResponse(documentId=document_id, deletedChunks=deleted)
