"""Idempotent Enterprise Ingestion Pipeline with PII sanitization and content-hash dedup."""

import hashlib
from collections.abc import Callable

from enterprise_rag.constants import DEFAULT_ENCODING
from enterprise_rag.domain.models import Chunk, Document
from enterprise_rag.domain.protocols import ChunkingStrategy, Embedder, VectorRepository
from enterprise_rag.indexing.bm25_index import OkapiBM25Index
from enterprise_rag.security.guardrails import EnterpriseGuardrails

DocumentReplacedListener = Callable[[str], None]


def document_fingerprint(document: Document, sanitized_body: str) -> str:
    """Hash everything that affects retrieval *or* authorization of a document.

    The ACL is part of the fingerprint on purpose: re-publishing the same text with a
    different classification or role list must re-index the chunks, otherwise stale
    (possibly more permissive) access metadata would stay live.
    """
    acl = document.acl
    parts = (
        document.title,
        acl.tenant_id,
        acl.classification,
        ",".join(sorted(acl.allowed_roles)),
        sanitized_body,
    )
    return hashlib.sha256("\x1f".join(parts).encode(DEFAULT_ENCODING)).hexdigest()


class IngestionPipeline:
    """Coordinates PII sanitization, chunking, contextual embedding, and dual indexing.

    Re-ingesting a changed document first removes all of its previous chunks from every
    index, so edited text and changed permissions never coexist with stale copies.
    Other components (graph index, caches) subscribe via `on_document_replaced`.
    """

    def __init__(
        self,
        chunker: ChunkingStrategy,
        embedder: Embedder,
        vector_store: VectorRepository,
        bm25_index: OkapiBM25Index,
        guardrails: EnterpriseGuardrails | None = None,
        on_document_replaced: DocumentReplacedListener | None = None,
    ) -> None:
        self._chunker = chunker
        self._embedder = embedder
        self._vector_store = vector_store
        self._bm25_index = bm25_index
        self._guardrails = guardrails or EnterpriseGuardrails()
        self._on_document_replaced = on_document_replaced
        self._fingerprints: dict[str, str] = {}

    def ingest_documents(self, documents: list[Document], force: bool = False) -> list[Chunk]:
        all_new_chunks: list[Chunk] = []
        for doc in documents:
            sanitized_body, _ = self._guardrails.redact_pii(doc.content)
            fingerprint = document_fingerprint(doc, sanitized_body)
            if not force and self._fingerprints.get(doc.doc_id) == fingerprint:
                continue

            self._remove_existing(doc.doc_id)
            sanitized_doc = Document(
                doc_id=doc.doc_id,
                title=doc.title,
                content=sanitized_body,
                acl=doc.acl,
                metadata=doc.metadata,
            )
            all_new_chunks.extend(self._chunker.chunk_document(sanitized_doc))
            self._fingerprints[doc.doc_id] = fingerprint

        if all_new_chunks:
            texts_to_embed = [c.contextualized_content for c in all_new_chunks]
            embeddings = self._embedder.embed_documents(texts_to_embed)
            self._vector_store.upsert(all_new_chunks, embeddings)
            self._bm25_index.upsert(all_new_chunks)

        return all_new_chunks

    def remove_document(self, doc_id: str) -> None:
        """Fully unindex a document and forget its fingerprint (so re-adding re-indexes it)."""
        self._remove_existing(doc_id)
        self._fingerprints.pop(doc_id, None)

    def _remove_existing(self, doc_id: str) -> None:
        self._vector_store.delete_document(doc_id)
        self._bm25_index.delete_document(doc_id)
        if self._on_document_replaced is not None:
            self._on_document_replaced(doc_id)
