"""Core RAG endpoints: health, ingest, query, streaming query, evaluation, metrics."""

import json
from collections.abc import Iterator
from dataclasses import asdict

from fastapi import APIRouter, HTTPException, status
from fastapi.responses import StreamingResponse

from apps.api.dependencies import AdminDep, OrchestratorDep, PrincipalDep
from apps.api.mappers import to_query_response
from apps.api.schemas.core import (
    EvalSummaryResponse,
    IngestRequest,
    IngestResponse,
    QueryRequest,
    QueryResponse,
)
from enterprise_rag import AccessControlPolicy, Document
from enterprise_rag.constants import (
    ERROR_TENANT_MISMATCH,
    ROUTE_EVALUATE,
    ROUTE_HEALTH,
    ROUTE_INGEST,
    ROUTE_METRICS,
    ROUTE_QUERY,
    ROUTE_QUERY_STREAM,
    SSE_EVENT_CITATIONS,
    SSE_EVENT_DONE,
    SSE_EVENT_TOKEN,
    SSE_MEDIA_TYPE,
    STATUS_HEALTHY,
    STATUS_INGESTED,
    TAG_CORE,
)
from enterprise_rag.evaluation.golden_runner import run_golden_evaluation

router = APIRouter(tags=[TAG_CORE])


def _sse(event: str, payload: object) -> str:
    return f"event: {event}\ndata: {json.dumps(payload)}\n\n"


@router.get(ROUTE_HEALTH)
def health_check(orchestrator: OrchestratorDep) -> dict[str, str | int | bool]:
    return {
        "status": STATUS_HEALTHY,
        "llm_model": orchestrator.llm.model_name,
        "indexed_chunks": orchestrator.vector_store.count(),
        "lab_mode": orchestrator.settings.lab_mode,
    }


@router.post(ROUTE_INGEST, response_model=IngestResponse)
def ingest_documents(
    payload: IngestRequest,
    caller: AdminDep,
    orchestrator: OrchestratorDep,
) -> IngestResponse:
    if any(item.tenant_id != caller.tenant_id for item in payload.documents):
        raise HTTPException(status.HTTP_403_FORBIDDEN, detail=ERROR_TENANT_MISMATCH)

    domain_docs = [
        Document(
            doc_id=item.doc_id,
            title=item.title,
            content=item.content,
            acl=AccessControlPolicy(
                tenant_id=item.tenant_id,
                classification=item.classification,
                allowed_roles=frozenset(item.allowed_roles),
            ),
            metadata=item.metadata,
        )
        for item in payload.documents
    ]
    indexed = orchestrator.ingest(domain_docs, force=payload.force)
    return IngestResponse(
        status=STATUS_INGESTED,
        chunks_indexed=indexed,
        total_chunks_in_store=orchestrator.vector_store.count(),
    )


@router.post(ROUTE_QUERY, response_model=QueryResponse)
def query_knowledge_base(
    payload: QueryRequest,
    principal: PrincipalDep,
    orchestrator: OrchestratorDep,
) -> QueryResponse:
    result = orchestrator.query(
        question=payload.question,
        principal=principal,
        top_k=payload.top_k,
        use_cache=payload.use_cache,
        enable_graph=payload.enable_graph,
    )
    return to_query_response(result)


@router.post(ROUTE_QUERY_STREAM)
def stream_query_knowledge_base(
    payload: QueryRequest,
    principal: PrincipalDep,
    orchestrator: OrchestratorDep,
) -> StreamingResponse:
    citations, token_stream, flags = orchestrator.stream_query(
        question=payload.question,
        principal=principal,
        top_k=payload.top_k,
    )

    def event_generator() -> Iterator[str]:
        yield _sse(
            SSE_EVENT_CITATIONS,
            {"citations": [asdict(c) for c in citations], "guardrail_flags": flags},
        )
        for token in token_stream:
            yield _sse(SSE_EVENT_TOKEN, {"token": token})
        yield _sse(SSE_EVENT_DONE, {})

    return StreamingResponse(event_generator(), media_type=SSE_MEDIA_TYPE)


@router.post(ROUTE_EVALUATE, response_model=EvalSummaryResponse)
def run_golden_evaluation_endpoint(orchestrator: OrchestratorDep) -> EvalSummaryResponse:
    summary = run_golden_evaluation(orchestrator)
    return EvalSummaryResponse(
        cases_evaluated=summary.cases_evaluated,
        mean_recall_at_k=summary.mean_recall_at_k,
        mean_mrr=summary.mean_mrr,
        mean_ndcg_at_k=summary.mean_ndcg_at_k,
        mean_faithfulness=summary.mean_faithfulness,
        mean_keyword_coverage=summary.mean_keyword_coverage,
        reports=[asdict(r) for r in summary.reports],
    )


@router.get(ROUTE_METRICS)
def operational_metrics(orchestrator: OrchestratorDep) -> dict[str, object]:
    return {
        "telemetry": orchestrator.telemetry.summary(),
        "semantic_cache": orchestrator.cache.stats,
    }
