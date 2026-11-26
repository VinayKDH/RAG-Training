"""Strict Pydantic v2 request/response DTOs for the core RAG API."""

from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from enterprise_rag.constants import (
    CLASSIFICATION_INTERNAL,
    DEFAULT_TENANT_ID,
    DEFAULT_TOP_K_FINAL,
    ROLE_EMPLOYEE,
)


class IngestDocumentItem(BaseModel):
    doc_id: str = Field(..., min_length=1)
    title: str = Field(..., min_length=1)
    content: str = Field(..., min_length=10)
    tenant_id: str = Field(default=DEFAULT_TENANT_ID)
    classification: str = Field(default=CLASSIFICATION_INTERNAL)
    allowed_roles: list[str] = Field(default_factory=lambda: [ROLE_EMPLOYEE])
    metadata: dict[str, Any] = Field(default_factory=dict)


class IngestRequest(BaseModel):
    documents: list[IngestDocumentItem]
    force: bool = False


class IngestResponse(BaseModel):
    status: str
    chunks_indexed: int
    total_chunks_in_store: int


class QueryRequest(BaseModel):
    question: str = Field(..., min_length=2, max_length=4000)
    top_k: int = Field(default=DEFAULT_TOP_K_FINAL, ge=1, le=20)
    use_cache: bool = True
    enable_graph: bool = True


class CitationDTO(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    chunk_id: str
    doc_id: str
    title: str
    section_path: str
    score: float
    excerpt: str


class RetrievedChunkDTO(BaseModel):
    """One chunk that reached the generator (already RBAC-filtered)."""

    chunk_id: str
    doc_id: str
    title: str
    section_path: str
    channel: str
    score: float
    dense_score: float
    sparse_score: float
    rerank_score: float | None
    excerpt: str


class SpanDTO(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    name: str
    duration_ms: float
    attributes: dict[str, Any]


class QueryResponse(BaseModel):
    query: str
    sanitized_query: str
    answer: str
    citations: list[CitationDTO]
    retrieved: list[RetrievedChunkDTO]
    cache_hit: bool
    crag_status: str
    rewritten_queries: list[str]
    graph_entities: list[str]
    guardrail_flags: list[str]
    latency_ms: float
    estimated_cost_usd: float
    spans: list[SpanDTO]


class EvalSummaryResponse(BaseModel):
    cases_evaluated: int
    mean_recall_at_k: float
    mean_mrr: float
    mean_ndcg_at_k: float
    mean_faithfulness: float
    mean_keyword_coverage: float
    reports: list[dict[str, Any]]
