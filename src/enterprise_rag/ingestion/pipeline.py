"""Idempotent Enterprise Ingestion Pipeline with PII sanitization and content-hash dedup."""

import hashlib

from enterprise_rag.domain.models import Chunk, Document
from enterprise_rag.domain.protocols import ChunkingStrategy, Embedder, VectorRepository
from enterprise_rag.indexing.bm25_index import OkapiBM25Index
from enterprise_rag.security.guardrails import EnterpriseGuardrails


class IngestionPipeline:
    """Coordinates PII sanitization, chunking, contextual embedding, and dual indexing."""

    def __init__(
        self,
        chunker: ChunkingStrategy,
        embedder: Embedder,
        vector_store: VectorRepository,
        bm25_index: OkapiBM25Index,
        guardrails: EnterpriseGuardrails | None = None,
    ) -> None:
        self._chunker = chunker
        self._embedder = embedder
        self._vector_store = vector_store
        self._bm25_index = bm25_index
        self._guardrails = guardrails or EnterpriseGuardrails()
        self._ingested_doc_hashes: dict[str, str] = {}

    def ingest_documents(self, documents: list[Document], force: bool = False) -> list[Chunk]:
        all_new_chunks: list[Chunk] = []
        for doc in documents:
            sanitized_body, _ = self._guardrails.redact_pii(doc.content)
            content_hash = hashlib.sha256(sanitized_body.encode("utf-8")).hexdigest()
            if not force and self._ingested_doc_hashes.get(doc.doc_id) == content_hash:
                continue

            sanitized_doc = Document(
                doc_id=doc.doc_id,
                title=doc.title,
                content=sanitized_body,
                acl=doc.acl,
                metadata=doc.metadata,
            )
            doc_chunks = self._chunker.chunk_document(sanitized_doc)
            all_new_chunks.extend(doc_chunks)
            self._ingested_doc_hashes[doc.doc_id] = content_hash

        if all_new_chunks:
            texts_to_embed = [c.contextualized_content for c in all_new_chunks]
            embeddings = self._embedder.embed_documents(texts_to_embed)
            self._vector_store.upsert(all_new_chunks, embeddings)
            self._bm25_index.upsert(all_new_chunks)

        return all_new_chunks
