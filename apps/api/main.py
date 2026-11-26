"""Production FastAPI Application exposing RBAC-enforced RAG, SSE Streaming, Eval & Metrics."""

import json
from collections.abc import Iterator
from dataclasses import asdict
from typing import Annotated

from fastapi import Depends, FastAPI
from fastapi.responses import StreamingResponse

from apps.api.dependencies import get_orchestrator, resolve_principal
from apps.api.schemas import (
    CitationDTO,
    EvalSummaryResponse,
    IngestRequest,
    IngestResponse,
    QueryRequest,
    QueryResponse,
    SpanDTO,
)
from enterprise_rag import AccessControlPolicy, Document, EnterpriseRAGOrchestrator, UserPrincipal
from enterprise_rag.constants import (
    API_DESCRIPTION,
    API_TITLE,
    API_VERSION,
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
)
from enterprise_rag.evaluation import RAGTriadEvaluator
from enterprise_rag.ingestion import load_golden_eval_dataset

OrchestratorDep = Annotated[EnterpriseRAGOrchestrator, Depends(get_orchestrator)]
PrincipalDep = Annotated[UserPrincipal, Depends(resolve_principal)]

app = FastAPI(
    title=API_TITLE,
    description=API_DESCRIPTION,
    version=API_VERSION,
)


@app.get(ROUTE_HEALTH)
def health_check(orchestrator: OrchestratorDep) -> dict[str, str | int]:
    return {
        "status": STATUS_HEALTHY,
        "llm_model": orchestrator.llm.model_name,
        "indexed_chunks": orchestrator.vector_store.count(),
    }


@app.post(ROUTE_INGEST, response_model=IngestResponse)
def ingest_documents(
    payload: IngestRequest,
    orchestrator: OrchestratorDep,
) -> IngestResponse:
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


@app.post(ROUTE_QUERY, response_model=QueryResponse)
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
    return QueryResponse(
        query=result.query,
        sanitized_query=result.sanitized_query,
        answer=result.answer,
        citations=[CitationDTO(**asdict(c)) for c in result.citations],
        cache_hit=result.cache_hit,
        crag_status=result.crag_status,
        rewritten_queries=result.rewritten_queries,
        graph_entities=result.graph_entities,
        guardrail_flags=result.guardrail_flags,
        latency_ms=result.latency_ms,
        estimated_cost_usd=result.estimated_cost_usd,
        spans=[SpanDTO(**asdict(s)) for s in result.spans],
    )


@app.post(ROUTE_QUERY_STREAM)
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
        citations_payload = json.dumps(
            {
                "citations": [asdict(c) for c in citations],
                "guardrail_flags": flags,
            }
        )
        yield f"event: {SSE_EVENT_CITATIONS}\ndata: {citations_payload}\n\n"
        for token in token_stream:
            yield f"event: {SSE_EVENT_TOKEN}\ndata: {json.dumps({'token': token})}\n\n"
        yield f"event: {SSE_EVENT_DONE}\ndata: {{}}\n\n"

    return StreamingResponse(event_generator(), media_type=SSE_MEDIA_TYPE)


@app.post(ROUTE_EVALUATE, response_model=EvalSummaryResponse)
def run_golden_evaluation(orchestrator: OrchestratorDep) -> EvalSummaryResponse:
    evaluator = RAGTriadEvaluator(orchestrator.embedder)
    cases = load_golden_eval_dataset()
    reports = []
    for case in cases:
        case_principal = UserPrincipal(
            principal_id=f"eval_{case['case_id']}",
            tenant_id=case["tenant_id"],
            roles=frozenset(case["roles"]),
        )
        resp = orchestrator.query(case["question"], principal=case_principal, use_cache=False)
        rep = evaluator.evaluate_response(
            case_id=case["case_id"],
            response=resp,
            expected_doc_ids=case["expected_doc_ids"],
            expected_keywords=case["expected_keywords"],
        )
        reports.append(rep)

    n = max(1, len(reports))
    return EvalSummaryResponse(
        cases_evaluated=len(reports),
        mean_recall_at_k=round(sum(r.recall_at_k for r in reports) / n, 4),
        mean_mrr=round(sum(r.mrr for r in reports) / n, 4),
        mean_ndcg_at_k=round(sum(r.ndcg_at_k for r in reports) / n, 4),
        mean_faithfulness=round(sum(r.faithfulness for r in reports) / n, 4),
        mean_keyword_coverage=round(sum(r.keyword_coverage for r in reports) / n, 4),
        reports=[asdict(r) for r in reports],
    )


@app.get(ROUTE_METRICS)
def operational_metrics(orchestrator: OrchestratorDep) -> dict[str, object]:
    return {
        "telemetry": orchestrator.telemetry.summary(),
        "semantic_cache": orchestrator.cache.stats,
    }
