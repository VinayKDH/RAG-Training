"""Tests for Golden Dataset Evaluation (IR + RAG Triad) & Telemetry Spans."""

from enterprise_rag import EnterpriseRAGOrchestrator, UserPrincipal
from enterprise_rag.evaluation import RAGTriadEvaluator
from enterprise_rag.ingestion import load_enterprise_corpus, load_golden_eval_dataset


def test_golden_eval_suite_meets_enterprise_slo() -> None:
    orchestrator = EnterpriseRAGOrchestrator()
    orchestrator.ingest(load_enterprise_corpus())
    evaluator = RAGTriadEvaluator(orchestrator.embedder)

    cases = load_golden_eval_dataset()
    reports = []
    for case in cases:
        principal = UserPrincipal(
            principal_id=case["case_id"],
            tenant_id=case["tenant_id"],
            roles=frozenset(case["roles"]),
        )
        resp = orchestrator.query(case["question"], principal=principal, use_cache=False)
        assert len(resp.spans) >= 3
        rep = evaluator.evaluate_response(
            case_id=case["case_id"],
            response=resp,
            expected_doc_ids=case["expected_doc_ids"],
            expected_keywords=case["expected_keywords"],
        )
        reports.append(rep)

    assert all(r.recall_at_k == 1.0 for r in reports)
    assert all(r.keyword_coverage == 1.0 for r in reports)
    assert all(r.faithfulness >= 0.90 for r in reports)
    summary = orchestrator.telemetry.summary()
    assert summary["total_requests"] == len(cases)
