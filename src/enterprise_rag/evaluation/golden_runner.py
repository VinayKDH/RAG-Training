"""Run the golden evaluation dataset against an orchestrator and aggregate the metrics."""

from dataclasses import dataclass
from statistics import fmean

from enterprise_rag.constants import METRIC_PRECISION_DIGITS
from enterprise_rag.domain.models import EvaluationReport, UserPrincipal
from enterprise_rag.engine import EnterpriseRAGOrchestrator
from enterprise_rag.evaluation.rag_triad import RAGTriadEvaluator
from enterprise_rag.ingestion import load_golden_eval_dataset

EVAL_PRINCIPAL_PREFIX = "eval_"


@dataclass(frozen=True)
class GoldenEvaluationSummary:
    reports: list[EvaluationReport]
    mean_recall_at_k: float
    mean_mrr: float
    mean_ndcg_at_k: float
    mean_faithfulness: float
    mean_keyword_coverage: float

    @property
    def cases_evaluated(self) -> int:
        return len(self.reports)


def _mean(values: list[float]) -> float:
    return round(fmean(values), METRIC_PRECISION_DIGITS) if values else 0.0


def run_golden_evaluation(engine: EnterpriseRAGOrchestrator) -> GoldenEvaluationSummary:
    evaluator = RAGTriadEvaluator(engine.embedder)
    reports: list[EvaluationReport] = []
    for case in load_golden_eval_dataset():
        principal = UserPrincipal(
            principal_id=f"{EVAL_PRINCIPAL_PREFIX}{case['case_id']}",
            tenant_id=case["tenant_id"],
            roles=frozenset(case["roles"]),
        )
        response = engine.query(case["question"], principal=principal, use_cache=False)
        reports.append(
            evaluator.evaluate_response(
                case_id=case["case_id"],
                response=response,
                expected_doc_ids=case["expected_doc_ids"],
                expected_keywords=case["expected_keywords"],
            )
        )
    return GoldenEvaluationSummary(
        reports=reports,
        mean_recall_at_k=_mean([r.recall_at_k for r in reports]),
        mean_mrr=_mean([r.mrr for r in reports]),
        mean_ndcg_at_k=_mean([r.ndcg_at_k for r in reports]),
        mean_faithfulness=_mean([r.faithfulness for r in reports]),
        mean_keyword_coverage=_mean([r.keyword_coverage for r in reports]),
    )
