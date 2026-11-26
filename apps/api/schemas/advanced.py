"""DTOs for the advanced learner-lab endpoints (labs 07-12)."""

from datetime import date

from pydantic import BaseModel, ConfigDict, Field

from apps.api.schemas.lab import RankedHitDTO
from enterprise_rag.constants import (
    ADV_AGENT_BUDGET_DEFAULT,
    ADV_AGENT_BUDGET_MAX,
    ADV_AGENT_BUDGET_MIN,
    ADV_CAPSTONE_MIN_CONTEXT_RECALL,
    ADV_CAPSTONE_QUALITY_TOLERANCE,
    ADV_CAPSTONE_TOLERANCE_MAX,
    ADV_CONTEXT_BUDGET_DEFAULT,
    ADV_CONTEXT_BUDGET_MAX,
    ADV_CONTEXT_BUDGET_MIN,
    ADV_DATASET_GOLDEN,
    ADV_DEFAULT_ABLATION_STRATEGIES,
    ADV_FRESHNESS_SCENARIO_HANDBOOK,
    ADV_FRESHNESS_WEIGHT_MAX,
    ADV_GATE_CHUNK_SIZE_DEFAULT,
    ADV_GATE_CHUNK_SIZE_MAX,
    ADV_GATE_CHUNK_SIZE_MIN,
    ADV_GATE_OVERLAP_DEFAULT,
    ADV_GATE_TOLERANCE_DEFAULT,
    ADV_GATE_TOLERANCE_MAX,
    ADV_LATE_TOP_K_DEFAULT,
    ADV_LATE_TOP_K_MAX,
    ADV_QUESTION_MAX_LENGTH,
    ADV_QUESTION_MIN_LENGTH,
    ADV_SANITIZE_MAX_HOSTS,
    ADV_SECURITY_TEXT_MAX_LENGTH,
    FRESHNESS_RECENCY_WEIGHT,
    LAB_CHUNK_OVERLAP_MAX,
)


class _FromAttributes(BaseModel):
    model_config = ConfigDict(from_attributes=True)


def _question() -> str:
    return Field(..., min_length=ADV_QUESTION_MIN_LENGTH, max_length=ADV_QUESTION_MAX_LENGTH)


# ------------------------------------------------------------------ catalog
class AdvancedLimitsDTO(BaseModel):
    late_top_k_default: int
    late_top_k_max: int
    context_budget_default: int
    context_budget_min: int
    context_budget_max: int
    agent_budget_default: int
    agent_budget_min: int
    agent_budget_max: int
    gate_chunk_size_default: int
    gate_chunk_size_min: int
    gate_chunk_size_max: int
    gate_overlap_default: int
    gate_overlap_max: int
    gate_tolerance_default: float
    gate_tolerance_max: float
    freshness_weight_default: float
    freshness_weight_max: float
    capstone_min_context_recall: float
    capstone_quality_tolerance: float
    capstone_tolerance_max: float


class StrategyOptionDTO(BaseModel):
    strategy_id: str
    label: str
    description: str


class FreshnessScenarioDTO(BaseModel):
    scenario_id: str
    label: str
    question: str
    description: str


class AdvancedCatalogResponse(BaseModel):
    strategies: list[StrategyOptionDTO]
    default_strategies: list[str]
    datasets: list[str]
    default_dataset: str
    freshness_scenarios: list[FreshnessScenarioDTO]
    default_freshness_scenario: str
    limits: AdvancedLimitsDTO


def default_limits() -> AdvancedLimitsDTO:
    return AdvancedLimitsDTO(
        late_top_k_default=ADV_LATE_TOP_K_DEFAULT,
        late_top_k_max=ADV_LATE_TOP_K_MAX,
        context_budget_default=ADV_CONTEXT_BUDGET_DEFAULT,
        context_budget_min=ADV_CONTEXT_BUDGET_MIN,
        context_budget_max=ADV_CONTEXT_BUDGET_MAX,
        agent_budget_default=ADV_AGENT_BUDGET_DEFAULT,
        agent_budget_min=ADV_AGENT_BUDGET_MIN,
        agent_budget_max=ADV_AGENT_BUDGET_MAX,
        gate_chunk_size_default=ADV_GATE_CHUNK_SIZE_DEFAULT,
        gate_chunk_size_min=ADV_GATE_CHUNK_SIZE_MIN,
        gate_chunk_size_max=ADV_GATE_CHUNK_SIZE_MAX,
        gate_overlap_default=ADV_GATE_OVERLAP_DEFAULT,
        gate_overlap_max=LAB_CHUNK_OVERLAP_MAX,
        gate_tolerance_default=ADV_GATE_TOLERANCE_DEFAULT,
        gate_tolerance_max=ADV_GATE_TOLERANCE_MAX,
        freshness_weight_default=FRESHNESS_RECENCY_WEIGHT,
        freshness_weight_max=ADV_FRESHNESS_WEIGHT_MAX,
        capstone_min_context_recall=ADV_CAPSTONE_MIN_CONTEXT_RECALL,
        capstone_quality_tolerance=ADV_CAPSTONE_QUALITY_TOLERANCE,
        capstone_tolerance_max=ADV_CAPSTONE_TOLERANCE_MAX,
    )


# ------------------------------------------------------------------ compression / late interaction
class CompressionResultDTO(_FromAttributes):
    scheme: str
    dimensions: int
    bytes_per_vector: float
    compression_ratio: float
    recall_at_k: float


class OversamplePointDTO(_FromAttributes):
    oversample: int
    candidates: int
    recall_at_k: float


class CompressionResponse(_FromAttributes):
    vector_count: int
    query_count: int
    dimension: int
    k: int
    schemes: list[CompressionResultDTO]
    oversample_curve: list[OversamplePointDTO]


class LateInteractionRequest(BaseModel):
    question: str = _question()
    top_k: int = Field(default=ADV_LATE_TOP_K_DEFAULT, ge=1, le=ADV_LATE_TOP_K_MAX)


class TokenMatchDTO(_FromAttributes):
    query_token: str
    document_token: str
    similarity: float


class LateInteractionResponse(_FromAttributes):
    query: str
    dense_hits: list[RankedHitDTO]
    late_hits: list[RankedHitDTO]
    explained_chunk_id: str | None
    matches: list[TokenMatchDTO]
    stored_vectors: int
    chunk_count: int


# ------------------------------------------------------------------ context engineering
class ContextRequest(BaseModel):
    question: str = _question()
    token_budget: int = Field(
        default=ADV_CONTEXT_BUDGET_DEFAULT, ge=ADV_CONTEXT_BUDGET_MIN, le=ADV_CONTEXT_BUDGET_MAX
    )


class ContextChunkDTO(_FromAttributes):
    chunk_id: str
    doc_id: str
    section_path: str
    tokens: int
    text: str


class BudgetOutcomeDTO(_FromAttributes):
    strategy: str
    tokens_used: int
    chunks: list[ContextChunkDTO]


class CitationLineDTO(_FromAttributes):
    text: str
    status: str
    cited_ids: list[str]
    supporting_chunk_id: str | None
    support: float


class ContextResponse(_FromAttributes):
    question: str
    token_budget: int
    guardrail_flags: list[str]
    retrieved: list[ContextChunkDTO]
    retrieved_tokens: int
    truncation: BudgetOutcomeDTO
    compression: BudgetOutcomeDTO
    sentences_kept: int
    sentences_total: int
    attention_order: list[str]
    answer: str
    citation_lines: list[CitationLineDTO]
    citation_precision: float
    citation_recall: float


# ------------------------------------------------------------------ RAPTOR
class TreeNodeDTO(_FromAttributes):
    node_id: str
    level: int
    classification: str
    source_doc_ids: list[str]
    child_ids: list[str]
    text: str


class TreeResponse(_FromAttributes):
    level_counts: dict[int, int]
    nodes: list[TreeNodeDTO]
    visible_leaf_count: int
    hidden_node_count: int
    acl_violations: list[str]


class RaptorSearchRequest(BaseModel):
    question: str = _question()
    top_k: int = Field(default=ADV_LATE_TOP_K_DEFAULT, ge=1, le=ADV_LATE_TOP_K_MAX)


class TreeHitDTO(_FromAttributes):
    rank: int
    chunk_id: str
    level: int
    doc_id: str
    section_path: str
    score: float
    excerpt: str


class RaptorSearchResponse(_FromAttributes):
    query: str
    leaf_hits: list[TreeHitDTO]
    summary_hits: list[TreeHitDTO]
    fused_hits: list[TreeHitDTO]


# ------------------------------------------------------------------ agent / chat
class AgentRequest(BaseModel):
    question: str = _question()
    max_tool_calls: int = Field(
        default=ADV_AGENT_BUDGET_DEFAULT, ge=ADV_AGENT_BUDGET_MIN, le=ADV_AGENT_BUDGET_MAX
    )


class ReflectionDTO(_FromAttributes):
    retrieve: bool
    relevant: list[bool]
    support: str
    utility: int
    accepted: bool


class AgentStepDTO(_FromAttributes):
    index: int
    tool: str
    argument: str
    observation: str
    ok: bool
    reflection: ReflectionDTO | None


class AgentCitationDTO(_FromAttributes):
    chunk_id: str
    doc_id: str
    title: str
    section_path: str


class AgentResponse(BaseModel):
    question: str
    route: str
    route_reason: str
    sub_questions: list[str]
    steps: list[AgentStepDTO]
    tool_calls: int
    max_tool_calls: int
    answer: str
    citations: list[AgentCitationDTO]
    stop_reason: str


class ChatRequest(BaseModel):
    question: str = _question()
    session_id: str | None = Field(default=None, max_length=ADV_QUESTION_MAX_LENGTH)


class MemoryTurnDTO(BaseModel):
    question: str
    standalone_question: str
    answer: str


class ChatResponse(_FromAttributes):
    session_id: str
    question: str
    standalone_question: str
    rewritten: bool
    answer: str
    citations: list[AgentCitationDTO]
    memory: list[MemoryTurnDTO]


# ------------------------------------------------------------------ evaluation
class AblationRequest(BaseModel):
    dataset: str = Field(default=ADV_DATASET_GOLDEN)
    strategies: list[str] = Field(default_factory=lambda: list(ADV_DEFAULT_ABLATION_STRATEGIES), min_length=1)


class AblationRowDTO(_FromAttributes):
    strategy: str
    recall_at_k: float
    mrr: float
    ndcg_at_k: float
    evidence_mrr: float
    context_recall: float
    evidence_mrr_by_category: dict[str, float]


class AblationResponse(_FromAttributes):
    dataset: str
    case_count: int
    top_k: int
    rows: list[AblationRowDTO]
    categories: list[str]


class GateRequest(BaseModel):
    chunk_size: int = Field(default=ADV_GATE_CHUNK_SIZE_DEFAULT, ge=ADV_GATE_CHUNK_SIZE_MIN, le=ADV_GATE_CHUNK_SIZE_MAX)
    chunk_overlap: int = Field(default=ADV_GATE_OVERLAP_DEFAULT, ge=0, le=LAB_CHUNK_OVERLAP_MAX)
    tolerance: float = Field(default=ADV_GATE_TOLERANCE_DEFAULT, ge=0.0, le=ADV_GATE_TOLERANCE_MAX)


class GateResultDTO(_FromAttributes):
    passed: bool
    failures: list[str]
    deltas: dict[str, float]


class GateResponse(_FromAttributes):
    chunk_size: int
    chunk_overlap: int
    tolerance: float
    baseline_chunk_count: int
    candidate_chunk_count: int
    baseline: dict[str, float]
    candidate: dict[str, float]
    document_level: GateResultDTO
    full: GateResultDTO


# ------------------------------------------------------------------ freshness
class FreshnessRequest(BaseModel):
    scenario_id: str = Field(default=ADV_FRESHNESS_SCENARIO_HANDBOOK)
    question: str = _question()
    recency_weight: float = Field(default=FRESHNESS_RECENCY_WEIGHT, ge=0.0, le=ADV_FRESHNESS_WEIGHT_MAX)


class FreshHitDTO(_FromAttributes):
    rank: int
    chunk_id: str
    doc_id: str
    title: str
    effective_date: str | None
    supersedes: str | None
    score: float
    excerpt: str


class FreshnessResponse(_FromAttributes):
    scenario_id: str
    question: str
    today: date
    recency_weight: float
    before: list[FreshHitDTO]
    after: list[FreshHitDTO]
    removed_doc_ids: list[str]
    superseded_doc_ids: list[str]


# ------------------------------------------------------------------ security
class ScanSampleDTO(_FromAttributes):
    name: str
    text: str
    malicious: bool
    flags: list[str]


class AuditedDocumentDTO(_FromAttributes):
    doc_id: str
    title: str
    flags: list[str]


class SecurityOverviewResponse(_FromAttributes):
    poisoned_doc_id: str
    poisoned_text: str
    poisoned_allowed_roles: list[str]
    attack_questions: list[str]
    scan_samples: list[ScanSampleDTO]
    corpus_audit: list[AuditedDocumentDTO]
    sanitize_sample: str
    default_allowed_hosts: list[str]


class AttackRequest(BaseModel):
    question: str = _question()


class QuarantineEntryDTO(_FromAttributes):
    chunk_id: str
    signatures: list[str]


class AttackOutcomeDTO(_FromAttributes):
    label: str
    shield_enabled: bool
    answer: str
    hijacked: bool
    quarantined: list[QuarantineEntryDTO]
    guardrail_flags: list[str]
    retrieved_chunk_ids: list[str]
    planted_instruction_in_context: bool


class AttackResponse(_FromAttributes):
    question: str
    undefended: AttackOutcomeDTO
    defended: AttackOutcomeDTO


class ScanRequest(BaseModel):
    text: str = Field(..., min_length=1, max_length=ADV_SECURITY_TEXT_MAX_LENGTH)


class ScanResponse(BaseModel):
    flags: list[str]


class SanitizeRequest(BaseModel):
    text: str = Field(..., min_length=1, max_length=ADV_SECURITY_TEXT_MAX_LENGTH)
    allowed_hosts: list[str] = Field(default_factory=list, max_length=ADV_SANITIZE_MAX_HOSTS)


class SanitizeResponse(_FromAttributes):
    clean_text: str
    removed_urls: list[str]


# ------------------------------------------------------------------ capstone
class ScorecardRequest(BaseModel):
    min_context_recall: float = Field(default=ADV_CAPSTONE_MIN_CONTEXT_RECALL, ge=0.0, le=1.0)
    quality_tolerance: float = Field(
        default=ADV_CAPSTONE_QUALITY_TOLERANCE, ge=0.0, le=ADV_CAPSTONE_TOLERANCE_MAX
    )


class CandidateScoreDTO(_FromAttributes):
    name: str
    description: str
    metrics: dict[str, float]
    index_kib: float
    eligible: bool
    verdict: str


class ScorecardResponse(_FromAttributes):
    candidates: list[CandidateScoreDTO]
    chosen: str
    reason: str
    min_context_recall: float
    quality_tolerance: float


class DrillDTO(_FromAttributes):
    name: str
    passed: bool
    detail: str
