"""High-level EnterpriseRAGOrchestrator Facade wiring all architectural subsystems."""

import time
from collections.abc import Iterator

from enterprise_rag.advanced.agentic_crag import CorrectiveRAGEngine
from enterprise_rag.advanced.graph_rag import EnterpriseGraphRAG
from enterprise_rag.config import RAGSettings
from enterprise_rag.constants import (
    ATTR_CACHE_HIT,
    ATTR_CRAG_STATUS,
    ATTR_MODEL_NAME,
    ATTR_RETRIEVED_COUNT,
    CRAG_STATUS_ABSTAINED,
    CRAG_STATUS_BLOCKED,
    GUARDRAIL_BLOCKED_MESSAGE,
    INSUFFICIENT_CONTEXT_FALLBACK_MESSAGE,
    RAG_GROUNDED_SYSTEM_PROMPT,
    RAG_USER_PROMPT_TEMPLATE,
    SPAN_CRAG_LOOP,
    SPAN_GUARDRAILS_INPUT,
    SPAN_LLM_GENERATION,
    SPAN_SEMANTIC_CACHE_LOOKUP,
    UNTRUSTED_CONTEXT_NOTICE,
    VECTOR_BACKEND_QDRANT,
)
from enterprise_rag.domain.models import (
    Citation,
    Document,
    RAGResponse,
    ScoredChunk,
    TraceSpanRecord,
    UserPrincipal,
)
from enterprise_rag.domain.protocols import ChunkingStrategy, VectorRepository
from enterprise_rag.indexing.bm25_index import OkapiBM25Index
from enterprise_rag.indexing.in_memory_store import InMemoryVectorStore
from enterprise_rag.indexing.qdrant_store import QdrantVectorStore
from enterprise_rag.ingestion.catalog import DocumentCatalog
from enterprise_rag.ingestion.chunkers import ParentChildChunker
from enterprise_rag.ingestion.pipeline import IngestionPipeline
from enterprise_rag.ops.semantic_cache import TenantIsolatedSemanticCache
from enterprise_rag.ops.telemetry import TelemetryCollector
from enterprise_rag.providers.factory import ProviderFactory
from enterprise_rag.retrieval.hybrid_retriever import HybridRetriever
from enterprise_rag.security.context_shield import ContextShield
from enterprise_rag.security.guardrails import EnterpriseGuardrails


class EnterpriseRAGOrchestrator:
    """Production Facade orchestrating Guardrails -> Cache -> CRAG + Hybrid + Graph -> LLM."""

    def __init__(
        self,
        settings: RAGSettings | None = None,
        chunker: ChunkingStrategy | None = None,
    ) -> None:
        self.settings = settings or RAGSettings()
        self.embedder = ProviderFactory.create_embedder(self.settings)
        self.llm = ProviderFactory.create_llm(self.settings)
        self.guardrails = EnterpriseGuardrails()
        self.shield = ContextShield(allowed_hosts=self.settings.allowed_host_set)
        self.telemetry = TelemetryCollector()
        self.cache = TenantIsolatedSemanticCache(
            similarity_threshold=self.settings.semantic_cache_threshold
        )

        self.vector_store: VectorRepository
        if self.settings.vector_backend.lower() == VECTOR_BACKEND_QDRANT:
            self.vector_store = QdrantVectorStore(
                dimension=self.embedder.dimension,
                url=self.settings.qdrant_url,
                collection_name=self.settings.qdrant_collection,
            )
        else:
            self.vector_store = InMemoryVectorStore()

        self.bm25_index = OkapiBM25Index()
        self.graph_rag = EnterpriseGraphRAG()
        self.chunker = chunker or ParentChildChunker()
        self.ingestion_pipeline = IngestionPipeline(
            chunker=self.chunker,
            embedder=self.embedder,
            vector_store=self.vector_store,
            bm25_index=self.bm25_index,
            guardrails=self.guardrails,
            on_document_replaced=self._forget_document,
        )
        self.catalog = DocumentCatalog()
        self.hybrid_retriever = HybridRetriever(
            embedder=self.embedder,
            vector_store=self.vector_store,
            bm25_index=self.bm25_index,
        )
        self.crag_engine = CorrectiveRAGEngine(
            hybrid_retriever=self.hybrid_retriever,
            graph_rag=self.graph_rag,
            llm=self.llm,
        )

    def ingest(self, documents: list[Document], force: bool = False) -> int:
        chunks = self.ingestion_pipeline.ingest_documents(documents, force=force)
        if chunks:
            self.graph_rag.index_chunks(chunks)
            changed_ids = {c.doc_id for c in chunks}
            for document in documents:
                if document.doc_id in changed_ids:
                    sanitized_body, _ = self.guardrails.redact_pii(document.content)
                    self.catalog.register(document, sanitized_body, chunks)
            # Knowledge changed: cached answers may now be stale or over-permissive.
            self.cache.invalidate()
        return len(chunks)

    def delete_document(self, doc_id: str) -> None:
        """Remove a document from every index, the catalog and cached answers."""
        self.ingestion_pipeline.remove_document(doc_id)
        self.catalog.remove(doc_id)
        self.cache.invalidate()

    def _forget_document(self, doc_id: str) -> None:
        """Drop derived state of a document that is about to be re-indexed."""
        self.graph_rag.remove_document(doc_id)

    @property
    def _system_prompt(self) -> str:
        if self.settings.context_shield_enabled:
            return RAG_GROUNDED_SYSTEM_PROMPT + UNTRUSTED_CONTEXT_NOTICE
        return RAG_GROUNDED_SYSTEM_PROMPT

    def _shield_context(self, chunks: list[ScoredChunk]) -> tuple[list[ScoredChunk], list[str]]:
        """Withhold chunks that carry instructions aimed at the model (indirect injection)."""
        if not self.settings.context_shield_enabled:
            return chunks, []
        result = self.shield.filter_chunks(chunks)
        flags = [
            f"quarantine:{chunk_id}:{'+'.join(names)}" for chunk_id, names in result.quarantined.items()
        ]
        return result.safe, flags

    @staticmethod
    def _format_context_and_citations(
        scored_chunks: list[ScoredChunk],
    ) -> tuple[str, list[Citation]]:
        blocks: list[str] = []
        citations: list[Citation] = []
        for item in scored_chunks:
            chunk = item.chunk
            blocks.append(
                f"[{chunk.chunk_id}] (Title: {chunk.title} | Section: {chunk.section_path})\n"
                f"{chunk.generation_text}"
            )
            excerpt = chunk.content[:180].replace("\n", " ")
            citations.append(
                Citation(
                    chunk_id=chunk.chunk_id,
                    doc_id=chunk.doc_id,
                    title=chunk.title,
                    section_path=chunk.section_path,
                    score=round(item.score, 4),
                    excerpt=excerpt,
                )
            )
        return "\n\n".join(blocks), citations

    def query(
        self,
        question: str,
        principal: UserPrincipal | None = None,
        top_k: int | None = None,
        use_cache: bool = True,
        enable_graph: bool = True,
    ) -> RAGResponse:
        t_start = time.perf_counter()
        caller = principal or UserPrincipal()
        k = top_k or self.settings.top_k_final
        spans: list[TraceSpanRecord] = []

        # 1. Input Guardrails (Prompt Injection & PII Redaction)
        with self.telemetry.trace_span(spans, SPAN_GUARDRAILS_INPUT) as g_attrs:
            inspection = self.guardrails.inspect_query(question)
            g_attrs["blocked"] = inspection.blocked
            g_attrs["flags"] = inspection.triggered_rules

        if inspection.blocked:
            elapsed = round((time.perf_counter() - t_start) * 1000.0, 2)
            self.telemetry.record_request(elapsed, 0.0)
            return RAGResponse(
                query=question,
                sanitized_query=inspection.sanitized_text,
                answer=GUARDRAIL_BLOCKED_MESSAGE,
                citations=[],
                retrieved_chunks=[],
                crag_status=CRAG_STATUS_BLOCKED,
                guardrail_flags=inspection.triggered_rules,
                latency_ms=elapsed,
                spans=spans,
            )

        sanitized_q = inspection.sanitized_text
        query_vec = self.embedder.embed_query(sanitized_q)

        # 2. Tenant-Isolated Semantic Cache Lookup
        if use_cache:
            with self.telemetry.trace_span(spans, SPAN_SEMANTIC_CACHE_LOOKUP) as c_attrs:
                cached = self.cache.lookup(query_vec, caller)
                c_attrs[ATTR_CACHE_HIT] = cached is not None
            if cached is not None:
                cached_answer, cached_citations = cached
                elapsed = round((time.perf_counter() - t_start) * 1000.0, 2)
                self.telemetry.record_request(elapsed, 0.0)
                return RAGResponse(
                    query=question,
                    sanitized_query=sanitized_q,
                    answer=cached_answer,
                    citations=cached_citations,
                    retrieved_chunks=[],
                    cache_hit=True,
                    guardrail_flags=inspection.triggered_rules,
                    latency_ms=elapsed,
                    spans=spans,
                )

        # 3. Corrective RAG + Hybrid + Graph Retrieval
        with self.telemetry.trace_span(spans, SPAN_CRAG_LOOP) as r_attrs:
            crag_res = self.crag_engine.execute(
                query=sanitized_q,
                principal=caller,
                top_k=k,
                enable_graph=enable_graph,
            )
            r_attrs[ATTR_CRAG_STATUS] = crag_res.status
            r_attrs[ATTR_RETRIEVED_COUNT] = len(crag_res.chunks)

        if crag_res.status == CRAG_STATUS_ABSTAINED or not crag_res.chunks:
            elapsed = round((time.perf_counter() - t_start) * 1000.0, 2)
            self.telemetry.record_request(elapsed, 0.0)
            return RAGResponse(
                query=question,
                sanitized_query=sanitized_q,
                answer=INSUFFICIENT_CONTEXT_FALLBACK_MESSAGE,
                citations=[],
                retrieved_chunks=[],
                crag_status=CRAG_STATUS_ABSTAINED,
                rewritten_queries=crag_res.rewritten_queries,
                graph_entities=crag_res.graph_entities,
                guardrail_flags=inspection.triggered_rules,
                latency_ms=elapsed,
                spans=spans,
            )

        # 3b. Context shield: never show the model instructions planted in documents
        usable_chunks, shield_flags = self._shield_context(crag_res.chunks)
        guardrail_flags = inspection.triggered_rules + shield_flags
        if not usable_chunks:
            elapsed = round((time.perf_counter() - t_start) * 1000.0, 2)
            self.telemetry.record_request(elapsed, 0.0)
            return RAGResponse(
                query=question,
                sanitized_query=sanitized_q,
                answer=INSUFFICIENT_CONTEXT_FALLBACK_MESSAGE,
                citations=[],
                retrieved_chunks=[],
                crag_status=CRAG_STATUS_ABSTAINED,
                rewritten_queries=crag_res.rewritten_queries,
                graph_entities=crag_res.graph_entities,
                guardrail_flags=guardrail_flags,
                latency_ms=elapsed,
                spans=spans,
            )

        # 4. Grounded LLM Synthesis with Inline Citations
        formatted_context, citations = self._format_context_and_citations(usable_chunks)
        user_prompt = RAG_USER_PROMPT_TEMPLATE.format(
            formatted_context=formatted_context,
            question=sanitized_q,
        )
        with self.telemetry.trace_span(spans, SPAN_LLM_GENERATION) as l_attrs:
            l_attrs[ATTR_MODEL_NAME] = self.llm.model_name
            answer = self.llm.generate(self._system_prompt, user_prompt)
        if self.settings.context_shield_enabled:
            answer, removed_urls = self.shield.sanitize_output(answer)
            guardrail_flags = guardrail_flags + [f"output_filter:{url}" for url in removed_urls]

        elapsed = round((time.perf_counter() - t_start) * 1000.0, 2)
        est_cost = self.telemetry.estimate_cost_usd(sanitized_q, formatted_context, answer)
        self.telemetry.record_request(elapsed, est_cost)
        final_crag_status = (
            CRAG_STATUS_ABSTAINED if answer.startswith("INSUFFICIENT_CONTEXT") else crag_res.status
        )

        response = RAGResponse(
            query=question,
            sanitized_query=sanitized_q,
            answer=answer,
            citations=[] if final_crag_status == CRAG_STATUS_ABSTAINED else citations,
            retrieved_chunks=usable_chunks,
            cache_hit=False,
            crag_status=final_crag_status,
            rewritten_queries=crag_res.rewritten_queries,
            graph_entities=crag_res.graph_entities,
            guardrail_flags=guardrail_flags,
            latency_ms=elapsed,
            estimated_cost_usd=est_cost,
            spans=spans,
        )

        if use_cache and not answer.startswith("INSUFFICIENT_CONTEXT"):
            self.cache.store(query_vec, caller, response)

        return response

    def stream_query(
        self,
        question: str,
        principal: UserPrincipal | None = None,
        top_k: int | None = None,
    ) -> tuple[list[Citation], Iterator[str], list[str]]:
        """Execute guardrails + retrieval synchronously, then stream grounded answer tokens."""
        caller = principal or UserPrincipal()
        k = top_k or self.settings.top_k_final
        inspection = self.guardrails.inspect_query(question)
        if inspection.blocked:
            return [], iter([GUARDRAIL_BLOCKED_MESSAGE]), inspection.triggered_rules

        crag_res = self.crag_engine.execute(
            query=inspection.sanitized_text,
            principal=caller,
            top_k=k,
            enable_graph=True,
        )
        if not crag_res.chunks:
            return [], iter([INSUFFICIENT_CONTEXT_FALLBACK_MESSAGE]), inspection.triggered_rules

        usable_chunks, shield_flags = self._shield_context(crag_res.chunks)
        flags = inspection.triggered_rules + shield_flags
        if not usable_chunks:
            return [], iter([INSUFFICIENT_CONTEXT_FALLBACK_MESSAGE]), flags

        formatted_context, citations = self._format_context_and_citations(usable_chunks)
        user_prompt = RAG_USER_PROMPT_TEMPLATE.format(
            formatted_context=formatted_context,
            question=inspection.sanitized_text,
        )
        token_stream = self.llm.stream_generate(self._system_prompt, user_prompt)
        return citations, token_stream, flags
