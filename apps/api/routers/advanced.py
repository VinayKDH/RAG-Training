"""Advanced learner-lab endpoints (labs 07-12). Thin: all logic lives in `enterprise_rag.lab.advanced`."""

from fastapi import APIRouter, Depends, HTTPException, status

from apps.api.dependencies import PrincipalDep, WorkbenchDep, require_lab_mode
from apps.api.mappers import to_agent_response
from apps.api.schemas.advanced import (
    AblationRequest,
    AblationResponse,
    AdvancedCatalogResponse,
    AgentRequest,
    AgentResponse,
    AttackRequest,
    AttackResponse,
    ChatRequest,
    ChatResponse,
    CompressionResponse,
    ContextRequest,
    ContextResponse,
    DrillDTO,
    FreshnessRequest,
    FreshnessResponse,
    FreshnessScenarioDTO,
    GateRequest,
    GateResponse,
    LateInteractionRequest,
    LateInteractionResponse,
    RaptorSearchRequest,
    RaptorSearchResponse,
    SanitizeRequest,
    SanitizeResponse,
    ScanRequest,
    ScanResponse,
    ScorecardRequest,
    ScorecardResponse,
    SecurityOverviewResponse,
    StrategyOptionDTO,
    TreeResponse,
    default_limits,
)
from enterprise_rag.constants import (
    ADV_DATASET_GOLDEN,
    ADV_DATASETS,
    ADV_DEFAULT_ABLATION_STRATEGIES,
    ADV_FRESHNESS_SCENARIO_HANDBOOK,
    ADV_FRESHNESS_SCENARIOS,
    ADV_STRATEGIES,
    ERROR_GATE_OVERLAP,
    ERROR_SESSION_NOT_FOUND,
    ERROR_UNKNOWN_DATASET,
    ERROR_UNKNOWN_SCENARIO,
    ERROR_UNKNOWN_STRATEGY,
    HTTP_STATUS_UNPROCESSABLE,
    ROUTE_ADV_ABLATION,
    ROUTE_ADV_AGENT,
    ROUTE_ADV_ATTACK,
    ROUTE_ADV_CATALOG,
    ROUTE_ADV_CHAT,
    ROUTE_ADV_COMPRESSION,
    ROUTE_ADV_CONTEXT,
    ROUTE_ADV_DRILLS,
    ROUTE_ADV_FRESHNESS,
    ROUTE_ADV_GATE,
    ROUTE_ADV_LATE,
    ROUTE_ADV_PREFIX,
    ROUTE_ADV_RAPTOR,
    ROUTE_ADV_RAPTOR_SEARCH,
    ROUTE_ADV_SANITIZE,
    ROUTE_ADV_SCAN,
    ROUTE_ADV_SCORECARD,
    ROUTE_ADV_SECURITY,
    TAG_LAB_ADVANCED,
)
from enterprise_rag.lab.advanced.evaluation_lab import UnknownStrategyError
from enterprise_rag.lab.advanced.freshness_lab import UnknownScenarioError

router = APIRouter(
    prefix=ROUTE_ADV_PREFIX,
    tags=[TAG_LAB_ADVANCED],
    dependencies=[Depends(require_lab_mode)],
)


def _unprocessable(detail: str) -> HTTPException:
    return HTTPException(HTTP_STATUS_UNPROCESSABLE, detail=detail)


@router.get(ROUTE_ADV_CATALOG, response_model=AdvancedCatalogResponse)
def catalog() -> AdvancedCatalogResponse:
    return AdvancedCatalogResponse(
        strategies=[StrategyOptionDTO(**meta) for meta in ADV_STRATEGIES],
        default_strategies=list(ADV_DEFAULT_ABLATION_STRATEGIES),
        datasets=list(ADV_DATASETS),
        default_dataset=ADV_DATASET_GOLDEN,
        freshness_scenarios=[FreshnessScenarioDTO(**scenario) for scenario in ADV_FRESHNESS_SCENARIOS],
        default_freshness_scenario=ADV_FRESHNESS_SCENARIO_HANDBOOK,
        limits=default_limits(),
    )


# ------------------------------------------------------------------ compression / late interaction
@router.get(ROUTE_ADV_COMPRESSION, response_model=CompressionResponse)
def compression(workbench: WorkbenchDep) -> CompressionResponse:
    return CompressionResponse.model_validate(workbench.compression.report)


@router.post(ROUTE_ADV_LATE, response_model=LateInteractionResponse)
def late_interaction(
    payload: LateInteractionRequest, principal: PrincipalDep, workbench: WorkbenchDep
) -> LateInteractionResponse:
    result = workbench.compression.late_search(payload.question, principal, payload.top_k)
    return LateInteractionResponse.model_validate(result)


# ------------------------------------------------------------------ context engineering
@router.post(ROUTE_ADV_CONTEXT, response_model=ContextResponse)
def context_engineering(
    payload: ContextRequest, principal: PrincipalDep, workbench: WorkbenchDep
) -> ContextResponse:
    result = workbench.context.run(payload.question, principal, payload.token_budget)
    return ContextResponse.model_validate(result)


# ------------------------------------------------------------------ RAPTOR
@router.get(ROUTE_ADV_RAPTOR, response_model=TreeResponse)
def raptor_tree(principal: PrincipalDep, workbench: WorkbenchDep) -> TreeResponse:
    return TreeResponse.model_validate(workbench.raptor.tree(principal))


@router.post(ROUTE_ADV_RAPTOR_SEARCH, response_model=RaptorSearchResponse)
def raptor_search(
    payload: RaptorSearchRequest, principal: PrincipalDep, workbench: WorkbenchDep
) -> RaptorSearchResponse:
    result = workbench.raptor.search(payload.question, principal, payload.top_k)
    return RaptorSearchResponse.model_validate(result)


# ------------------------------------------------------------------ agent / conversation
@router.post(ROUTE_ADV_AGENT, response_model=AgentResponse)
def run_agent(payload: AgentRequest, principal: PrincipalDep, workbench: WorkbenchDep) -> AgentResponse:
    run = workbench.agent.run_agent(payload.question, principal, payload.max_tool_calls)
    return to_agent_response(run, payload.max_tool_calls)


@router.post(ROUTE_ADV_CHAT, response_model=ChatResponse)
def chat(payload: ChatRequest, principal: PrincipalDep, workbench: WorkbenchDep) -> ChatResponse:
    try:
        result = workbench.agent.chat(payload.question, principal, payload.session_id)
    except KeyError:
        # Same response for "unknown" and "belongs to someone else".
        raise HTTPException(status.HTTP_404_NOT_FOUND, detail=ERROR_SESSION_NOT_FOUND) from None
    return ChatResponse.model_validate(result)


# ------------------------------------------------------------------ evaluation
@router.post(ROUTE_ADV_ABLATION, response_model=AblationResponse)
def ablation(payload: AblationRequest, workbench: WorkbenchDep) -> AblationResponse:
    if payload.dataset not in ADV_DATASETS:
        raise _unprocessable(ERROR_UNKNOWN_DATASET)
    try:
        report = workbench.evaluation.ablation(payload.dataset, payload.strategies)
    except UnknownStrategyError:
        raise _unprocessable(ERROR_UNKNOWN_STRATEGY) from None
    return AblationResponse.model_validate(report)


@router.post(ROUTE_ADV_GATE, response_model=GateResponse)
def regression_gate(payload: GateRequest, workbench: WorkbenchDep) -> GateResponse:
    if payload.chunk_overlap >= payload.chunk_size:
        raise _unprocessable(ERROR_GATE_OVERLAP)
    report = workbench.evaluation.gate(payload.chunk_size, payload.chunk_overlap, payload.tolerance)
    return GateResponse.model_validate(report)


# ------------------------------------------------------------------ freshness
@router.post(ROUTE_ADV_FRESHNESS, response_model=FreshnessResponse)
def freshness(
    payload: FreshnessRequest, principal: PrincipalDep, workbench: WorkbenchDep
) -> FreshnessResponse:
    try:
        result = workbench.freshness.run(
            payload.scenario_id, payload.question, principal, payload.recency_weight
        )
    except UnknownScenarioError:
        raise _unprocessable(ERROR_UNKNOWN_SCENARIO) from None
    return FreshnessResponse.model_validate(result)


# ------------------------------------------------------------------ security
@router.get(ROUTE_ADV_SECURITY, response_model=SecurityOverviewResponse)
def security_overview(workbench: WorkbenchDep) -> SecurityOverviewResponse:
    return SecurityOverviewResponse.model_validate(workbench.security.overview())


@router.post(ROUTE_ADV_ATTACK, response_model=AttackResponse)
def security_attack(
    payload: AttackRequest, principal: PrincipalDep, workbench: WorkbenchDep
) -> AttackResponse:
    return AttackResponse.model_validate(workbench.security.attack(payload.question, principal))


@router.post(ROUTE_ADV_SCAN, response_model=ScanResponse)
def security_scan(payload: ScanRequest, workbench: WorkbenchDep) -> ScanResponse:
    return ScanResponse(flags=workbench.security.scan(payload.text))


@router.post(ROUTE_ADV_SANITIZE, response_model=SanitizeResponse)
def security_sanitize(payload: SanitizeRequest, workbench: WorkbenchDep) -> SanitizeResponse:
    return SanitizeResponse.model_validate(
        workbench.security.sanitize(payload.text, payload.allowed_hosts)
    )


# ------------------------------------------------------------------ capstone
@router.post(ROUTE_ADV_SCORECARD, response_model=ScorecardResponse)
def capstone_scorecard(payload: ScorecardRequest, workbench: WorkbenchDep) -> ScorecardResponse:
    card = workbench.capstone.scorecard(payload.min_context_recall, payload.quality_tolerance)
    return ScorecardResponse.model_validate(card)


@router.post(ROUTE_ADV_DRILLS, response_model=list[DrillDTO])
def capstone_drills(workbench: WorkbenchDep) -> list[DrillDTO]:
    return [DrillDTO.model_validate(drill) for drill in workbench.capstone.drills()]
