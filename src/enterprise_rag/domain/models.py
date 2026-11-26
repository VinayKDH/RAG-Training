"""Core domain entities and value objects for Enterprise RAG."""

from dataclasses import dataclass, field
from typing import Any

from enterprise_rag.constants import (
    CLASSIFICATION_PUBLIC,
    CRAG_STATUS_CORRECT,
    DEFAULT_PRINCIPAL_ID,
    DEFAULT_TENANT_ID,
    ROLE_PUBLIC,
)


@dataclass(frozen=True)
class AccessControlPolicy:
    """Document-level security policy enforced prior to retrieval scoring."""

    tenant_id: str = DEFAULT_TENANT_ID
    classification: str = CLASSIFICATION_PUBLIC
    allowed_roles: frozenset[str] = field(default_factory=lambda: frozenset({ROLE_PUBLIC}))


@dataclass(frozen=True)
class UserPrincipal:
    """Authenticated caller security context for RBAC/ABAC enforcement."""

    principal_id: str = DEFAULT_PRINCIPAL_ID
    tenant_id: str = DEFAULT_TENANT_ID
    roles: frozenset[str] = field(default_factory=lambda: frozenset({ROLE_PUBLIC}))


@dataclass(frozen=True)
class Document:
    """Raw enterprise source document with governance metadata."""

    doc_id: str
    title: str
    content: str
    acl: AccessControlPolicy
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class Chunk:
    """Indexed knowledge unit with optional parent link and contextualized text."""

    chunk_id: str
    doc_id: str
    title: str
    content: str
    contextualized_content: str
    section_path: str
    acl: AccessControlPolicy
    parent_chunk_id: str | None = None
    parent_content: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def generation_text(self) -> str:
        """Return parent text when using small-to-big retrieval, else chunk text."""
        return self.parent_content if self.parent_content else self.content


@dataclass(frozen=True)
class ScoredChunk:
    """Retrieved chunk paired with calibrated score and provenance channel."""

    chunk: Chunk
    score: float
    channel: str = "hybrid"
    dense_score: float = 0.0
    sparse_score: float = 0.0
    rerank_score: float | None = None


@dataclass(frozen=True)
class Citation:
    """Verifiable provenance reference returned with every RAG answer."""

    chunk_id: str
    doc_id: str
    title: str
    section_path: str
    score: float
    excerpt: str


@dataclass
class TraceSpanRecord:
    """Lightweight OpenTelemetry-compatible span record for observability."""

    name: str
    duration_ms: float
    attributes: dict[str, Any] = field(default_factory=dict)


@dataclass
class RAGResponse:
    """Complete enterprise RAG response envelope."""

    query: str
    sanitized_query: str
    answer: str
    citations: list[Citation]
    retrieved_chunks: list[ScoredChunk]
    cache_hit: bool = False
    crag_status: str = CRAG_STATUS_CORRECT
    rewritten_queries: list[str] = field(default_factory=list)
    graph_entities: list[str] = field(default_factory=list)
    guardrail_flags: list[str] = field(default_factory=list)
    latency_ms: float = 0.0
    estimated_cost_usd: float = 0.0
    spans: list[TraceSpanRecord] = field(default_factory=list)


@dataclass(frozen=True)
class EvaluationReport:
    """Combined classical IR and RAG Triad evaluation metrics."""

    case_id: str
    question: str
    recall_at_k: float
    precision_at_k: float
    mrr: float
    ndcg_at_k: float
    context_precision: float
    context_recall: float
    faithfulness: float
    answer_relevance: float
    keyword_coverage: float
    latency_ms: float
