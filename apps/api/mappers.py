"""Domain -> DTO mapping helpers (keeps routers thin)."""

from dataclasses import asdict

from apps.api.schemas.core import CitationDTO, QueryResponse, RetrievedChunkDTO, SpanDTO
from apps.api.schemas.lab import DocumentDetailDTO, DocumentSummaryDTO
from enterprise_rag.constants import LAB_EXCERPT_CHARS
from enterprise_rag.domain.models import RAGResponse, ScoredChunk
from enterprise_rag.ingestion.catalog import DocumentRecord


def _retrieved_dto(item: ScoredChunk) -> RetrievedChunkDTO:
    chunk = item.chunk
    return RetrievedChunkDTO(
        chunk_id=chunk.chunk_id,
        doc_id=chunk.doc_id,
        title=chunk.title,
        section_path=chunk.section_path,
        channel=item.channel,
        score=round(item.score, 4),
        dense_score=round(item.dense_score, 4),
        sparse_score=round(item.sparse_score, 4),
        rerank_score=None if item.rerank_score is None else round(item.rerank_score, 4),
        excerpt=chunk.content[:LAB_EXCERPT_CHARS].replace("\n", " "),
    )


def to_query_response(result: RAGResponse) -> QueryResponse:
    return QueryResponse(
        query=result.query,
        sanitized_query=result.sanitized_query,
        answer=result.answer,
        citations=[CitationDTO.model_validate(c) for c in result.citations],
        retrieved=[_retrieved_dto(item) for item in result.retrieved_chunks],
        cache_hit=result.cache_hit,
        crag_status=result.crag_status,
        rewritten_queries=result.rewritten_queries,
        graph_entities=result.graph_entities,
        guardrail_flags=result.guardrail_flags,
        latency_ms=result.latency_ms,
        estimated_cost_usd=result.estimated_cost_usd,
        spans=[SpanDTO(**asdict(s)) for s in result.spans],
    )


def to_document_summary(record: DocumentRecord) -> DocumentSummaryDTO:
    return DocumentSummaryDTO(
        doc_id=record.doc_id,
        title=record.title,
        tenant_id=record.acl.tenant_id,
        classification=record.acl.classification,
        allowed_roles=sorted(record.acl.allowed_roles),
        chunk_count=record.chunk_count,
        char_count=record.char_count,
    )


def to_document_detail(record: DocumentRecord) -> DocumentDetailDTO:
    return DocumentDetailDTO(**to_document_summary(record).model_dump(), content=record.content)
