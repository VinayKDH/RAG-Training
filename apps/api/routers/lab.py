"""Learner-lab endpoints backing the interactive UI (mounted only in lab mode)."""

from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, Query, status

from apps.api.dependencies import (
    AdminDep,
    ComparatorDep,
    ExplorerDep,
    OrchestratorDep,
    PrincipalDep,
    require_lab_mode,
)
from apps.api.mappers import to_document_detail, to_document_summary
from apps.api.schemas.lab import (
    AccessMatrixResponse,
    AccessMatrixRowDTO,
    ChunkerDTO,
    ChunkingLimitsDTO,
    ChunkPreviewRequest,
    ChunkPreviewResponse,
    CompareRequest,
    CompareResponse,
    DocumentDetailDTO,
    DocumentSummaryDTO,
    GraphResponse,
    IdentityHeadersDTO,
    LabConfigResponse,
    PersonaDTO,
    ResetResponse,
    StrategyDTO,
    TourStepDTO,
)
from enterprise_rag.constants import (
    ERROR_DOCUMENT_NOT_FOUND,
    ERROR_PREVIEW_SOURCE,
    ERROR_UNKNOWN_CHUNKER,
    HEADER_TENANT_ID,
    HEADER_USER_ID,
    HEADER_USER_ROLES,
    HTTP_STATUS_UNPROCESSABLE,
    LAB_CHUNK_OVERLAP_MAX,
    LAB_CHUNK_SIZE_MAX,
    LAB_CHUNK_SIZE_MIN,
    LAB_CHUNKERS,
    LAB_MAX_PREVIEW_CHARS,
    LAB_PREVIEW_CHUNK_SIZE_DEFAULT,
    LAB_PREVIEW_OVERLAP_DEFAULT,
    LAB_RETRIEVAL_STRATEGIES,
    LAB_TOUR_STEPS,
    ROUTE_LAB_ACCESS_MATRIX,
    ROUTE_LAB_CHUNK_PREVIEW,
    ROUTE_LAB_COMPARE,
    ROUTE_LAB_CONFIG,
    ROUTE_LAB_DOCUMENT_DETAIL,
    ROUTE_LAB_DOCUMENTS,
    ROUTE_LAB_GRAPH,
    ROUTE_LAB_PREFIX,
    ROUTE_LAB_RESET,
    TAG_LAB,
)
from enterprise_rag.lab import (
    UnknownChunkerError,
    build_access_matrix,
    default_persona_id,
    list_personas,
    reset_to_reference_corpus,
)

router = APIRouter(
    prefix=ROUTE_LAB_PREFIX,
    tags=[TAG_LAB],
    dependencies=[Depends(require_lab_mode)],
)


@router.get(ROUTE_LAB_CONFIG, response_model=LabConfigResponse)
def lab_config(orchestrator: OrchestratorDep) -> LabConfigResponse:
    return LabConfigResponse(
        lab_mode=orchestrator.settings.lab_mode,
        llm_model=orchestrator.llm.model_name,
        vector_backend=orchestrator.settings.vector_backend,
        default_persona_id=default_persona_id(),
        identity_headers=IdentityHeadersDTO(
            tenant_id=HEADER_TENANT_ID,
            user_id=HEADER_USER_ID,
            user_roles=HEADER_USER_ROLES,
        ),
        personas=[PersonaDTO.model_validate(p) for p in list_personas()],
        tour_steps=[TourStepDTO(**step) for step in LAB_TOUR_STEPS],
        retrieval_strategies=[StrategyDTO(**s) for s in LAB_RETRIEVAL_STRATEGIES],
        chunkers=[ChunkerDTO(**c) for c in LAB_CHUNKERS],
        max_preview_chars=LAB_MAX_PREVIEW_CHARS,
        chunking=ChunkingLimitsDTO(
            size_default=LAB_PREVIEW_CHUNK_SIZE_DEFAULT,
            size_min=LAB_CHUNK_SIZE_MIN,
            size_max=LAB_CHUNK_SIZE_MAX,
            overlap_default=LAB_PREVIEW_OVERLAP_DEFAULT,
            overlap_max=LAB_CHUNK_OVERLAP_MAX,
        ),
    )


@router.get(ROUTE_LAB_DOCUMENTS, response_model=list[DocumentSummaryDTO])
def list_readable_documents(
    principal: PrincipalDep, orchestrator: OrchestratorDep
) -> list[DocumentSummaryDTO]:
    return [to_document_summary(r) for r in orchestrator.catalog.readable_by(principal)]


@router.get(ROUTE_LAB_DOCUMENT_DETAIL, response_model=DocumentDetailDTO)
def read_document(
    doc_id: str, principal: PrincipalDep, orchestrator: OrchestratorDep
) -> DocumentDetailDTO:
    record = orchestrator.catalog.get_readable(doc_id, principal)
    if record is None:
        # Same response for "missing" and "forbidden": never confirm that a document exists.
        raise HTTPException(status.HTTP_404_NOT_FOUND, detail=ERROR_DOCUMENT_NOT_FOUND)
    return to_document_detail(record)


@router.get(ROUTE_LAB_ACCESS_MATRIX, response_model=AccessMatrixResponse)
def access_matrix(orchestrator: OrchestratorDep) -> AccessMatrixResponse:
    personas = list_personas()
    return AccessMatrixResponse(
        personas=[PersonaDTO.model_validate(p) for p in personas],
        rows=[
            AccessMatrixRowDTO.model_validate(row)
            for row in build_access_matrix(orchestrator.catalog, personas)
        ],
    )


@router.post(ROUTE_LAB_COMPARE, response_model=CompareResponse)
def compare_retrieval(
    payload: CompareRequest, principal: PrincipalDep, comparator: ComparatorDep
) -> CompareResponse:
    result = comparator.compare(payload.question, principal, top_k=payload.top_k)
    return CompareResponse.model_validate(result)


@router.post(ROUTE_LAB_CHUNK_PREVIEW, response_model=ChunkPreviewResponse)
def preview_chunking(
    payload: ChunkPreviewRequest,
    principal: PrincipalDep,
    orchestrator: OrchestratorDep,
    explorer: ExplorerDep,
) -> ChunkPreviewResponse:
    if (payload.text is None) == (payload.doc_id is None):
        raise HTTPException(HTTP_STATUS_UNPROCESSABLE, detail=ERROR_PREVIEW_SOURCE)

    if payload.doc_id is not None:
        record = orchestrator.catalog.get_readable(payload.doc_id, principal)
        if record is None:
            raise HTTPException(status.HTTP_404_NOT_FOUND, detail=ERROR_DOCUMENT_NOT_FOUND)
        text = record.content
    else:
        text = payload.text or ""

    try:
        preview = explorer.preview(
            text, payload.chunker_id, chunk_size=payload.chunk_size, overlap=payload.overlap
        )
    except UnknownChunkerError as exc:
        raise HTTPException(HTTP_STATUS_UNPROCESSABLE, detail=ERROR_UNKNOWN_CHUNKER) from exc
    return ChunkPreviewResponse.model_validate(preview)


@router.get(ROUTE_LAB_GRAPH, response_model=GraphResponse)
def knowledge_graph(
    principal: PrincipalDep,
    orchestrator: OrchestratorDep,
    question: Annotated[str | None, Query(max_length=1000)] = None,
) -> GraphResponse:
    view = orchestrator.graph_rag.export_view(principal, query=question)
    return GraphResponse.model_validate(view)


@router.post(ROUTE_LAB_RESET, response_model=ResetResponse)
def reset_lab(caller: AdminDep, orchestrator: OrchestratorDep) -> ResetResponse:
    """Undo learner experiments (admin only): restore the reference corpus and ACLs."""
    summary = reset_to_reference_corpus(orchestrator)
    return ResetResponse(
        removed_documents=summary.removed_documents, restored_chunks=summary.restored_chunks
    )
