"""Document store in Python dicts. For local runs and tests: lost on restart. Mirrors the Postgres store."""

from datetime import datetime, timezone

from .base import DocumentRef, NewChunk, PageResult, StoredDocument


class InMemoryDocumentStore:
    def __init__(self):
        self.documents: dict[DocumentRef, dict] = {}  # ref -> {"id", "kind", "language", "updated_at"}
        self.chunks: dict[int, list[NewChunk]] = {}  # document id -> passages
        self._next_id = 1

    async def replace_page(self, ref: DocumentRef, language: str, page: int, chunks: list[NewChunk]) -> PageResult:
        doc = self.documents.get(ref)
        if doc is None:
            doc = {"id": self._next_id, "kind": "manual"}
            self._next_id += 1
            self.documents[ref] = doc
            self.chunks[doc["id"]] = []
        doc.update(language=language, updated_at=datetime.now(timezone.utc))
        rows = self.chunks[doc["id"]]
        keep = [c for c in rows if c.page != page]
        self.chunks[doc["id"]] = keep + list(chunks)
        return PageResult(document_id=doc["id"], replaced=len(rows) - len(keep))

    async def list_documents(
        self, brand_domain: str, product_external_id: str, original_content_key: str | None = None
    ) -> list[StoredDocument]:
        result = []
        for ref, doc in self.documents.items():
            if (ref.brand_domain, ref.product_external_id) != (brand_domain, product_external_id):
                continue
            if original_content_key is not None and ref.original_content_key != original_content_key:
                continue
            rows = self.chunks[doc["id"]]
            pages = {c.page for c in rows}
            result.append(StoredDocument(doc["id"], ref.original_content_key, doc["kind"], doc["language"],
                                         len(pages), max(pages, default=None), len(rows), doc["updated_at"]))
        return sorted(result, key=lambda d: d.document_id)

    async def delete_document(self, ref: DocumentRef) -> tuple[int, int] | None:
        doc = self.documents.pop(ref, None)
        if doc is None:
            return None
        return doc["id"], len(self.chunks.pop(doc["id"]))
