"""DTOs for the learner-lab endpoints."""

from pydantic import BaseModel, ConfigDict, Field

from enterprise_rag.constants import (
    CHUNKER_STRUCTURE,
    LAB_CHUNK_OVERLAP_MAX,
    LAB_CHUNK_SIZE_MAX,
    LAB_CHUNK_SIZE_MIN,
    LAB_COMPARE_TOP_K_DEFAULT,
    LAB_COMPARE_TOP_K_MAX,
    LAB_MAX_PREVIEW_CHARS,
    LAB_PREVIEW_CHUNK_SIZE_DEFAULT,
    LAB_PREVIEW_OVERLAP_DEFAULT,
)


class _FromAttributes(BaseModel):
    model_config = ConfigDict(from_attributes=True)


# ------------------------------------------------------------------ config / catalogs
class PersonaDTO(_FromAttributes):
    persona_id: str
    label: str
    description: str
    tenant_id: str
    roles: list[str]


class TourStepDTO(BaseModel):
    step_id: str
    title: str
    view: str
    persona_id: str
    question: str
    lesson: str


class StrategyDTO(BaseModel):
    strategy_id: str
    label: str
    description: str


class ChunkerDTO(BaseModel):
    chunker_id: str
    label: str
    description: str


class IdentityHeadersDTO(BaseModel):
    tenant_id: str
    user_id: str
    user_roles: str


class ChunkingLimitsDTO(BaseModel):
    size_default: int
    size_min: int
    size_max: int
    overlap_default: int
    overlap_max: int


class LabConfigResponse(BaseModel):
    lab_mode: bool
    llm_model: str
    vector_backend: str
    default_persona_id: str
    identity_headers: IdentityHeadersDTO
    personas: list[PersonaDTO]
    tour_steps: list[TourStepDTO]
    retrieval_strategies: list[StrategyDTO]
    chunkers: list[ChunkerDTO]
    max_preview_chars: int
    chunking: ChunkingLimitsDTO


# ------------------------------------------------------------------ documents
class DocumentSummaryDTO(BaseModel):
    doc_id: str
    title: str
    tenant_id: str
    classification: str
    allowed_roles: list[str]
    chunk_count: int
    char_count: int


class DocumentDetailDTO(DocumentSummaryDTO):
    content: str


class AccessMatrixRowDTO(_FromAttributes):
    doc_id: str
    title: str
    tenant_id: str
    classification: str
    allowed_roles: list[str]
    access: dict[str, bool]


class AccessMatrixResponse(BaseModel):
    personas: list[PersonaDTO]
    rows: list[AccessMatrixRowDTO]


# ------------------------------------------------------------------ retrieval comparison
class CompareRequest(BaseModel):
    question: str = Field(..., min_length=2, max_length=1000)
    top_k: int = Field(default=LAB_COMPARE_TOP_K_DEFAULT, ge=1, le=LAB_COMPARE_TOP_K_MAX)


class RankedHitDTO(_FromAttributes):
    rank: int
    chunk_id: str
    doc_id: str
    title: str
    section_path: str
    score: float
    excerpt: str


class LaneResultDTO(_FromAttributes):
    strategy_id: str
    label: str
    description: str
    latency_ms: float
    hits: list[RankedHitDTO]


class CompareResponse(_FromAttributes):
    query: str
    sanitized_query: str
    blocked: bool
    guardrail_flags: list[str]
    lanes: list[LaneResultDTO]


# ------------------------------------------------------------------ chunking
class ChunkPreviewRequest(BaseModel):
    text: str | None = Field(default=None, max_length=LAB_MAX_PREVIEW_CHARS)
    doc_id: str | None = None
    chunker_id: str = CHUNKER_STRUCTURE
    chunk_size: int = Field(
        default=LAB_PREVIEW_CHUNK_SIZE_DEFAULT, ge=LAB_CHUNK_SIZE_MIN, le=LAB_CHUNK_SIZE_MAX
    )
    overlap: int = Field(default=LAB_PREVIEW_OVERLAP_DEFAULT, ge=0, le=LAB_CHUNK_OVERLAP_MAX)


class ChunkViewDTO(_FromAttributes):
    index: int
    section_path: str
    content: str
    token_count: int
    has_parent: bool
    parent_chunk_id: str | None
    parent_token_count: int | None
    contextual_prefix: str
    orphaned_table_rows: bool


class ChunkPreviewResponse(_FromAttributes):
    chunker_id: str
    chunk_count: int
    mean_tokens: float
    max_tokens: int
    orphaned_table_chunks: int
    chunks: list[ChunkViewDTO]


# ------------------------------------------------------------------ graph
class GraphNodeDTO(_FromAttributes):
    entity_id: str
    label: str
    score: float
    is_seed: bool
    degree: int


class GraphEdgeDTO(_FromAttributes):
    source: str
    target: str
    relation: str
    weight: float


class GraphResponse(_FromAttributes):
    nodes: list[GraphNodeDTO]
    edges: list[GraphEdgeDTO]
    seeds: list[str]


# ------------------------------------------------------------------ reset
class ResetResponse(BaseModel):
    removed_documents: int
    restored_chunks: int
