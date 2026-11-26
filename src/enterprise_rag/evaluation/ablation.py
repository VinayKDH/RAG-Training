"""Ablation study: measure what each retrieval component actually contributes.

Two levels of judgement are reported because they answer different questions:

* **Document level** (`recall_at_k`, `mrr`, `ndcg_at_k`): did we find the right *file*?
  Easy to score high on small corpora, so it hides weak retrievers.
* **Evidence level** (`evidence_mrr`, `context_recall`): did the retrieved *text* contain the
  facts needed to answer? `evidence_mrr` rewards ranking a single chunk that holds every
  expected fact first; `context_recall` is the share of facts present anywhere in the top-k.
"""

from collections.abc import Mapping
from dataclasses import dataclass, field
from statistics import fmean

from enterprise_rag.constants import ABLATION_DEFAULT_TOP_K, METRIC_PRECISION_DIGITS
from enterprise_rag.domain.models import ScoredChunk, UserPrincipal
from enterprise_rag.domain.protocols import StrategyRunner
from enterprise_rag.evaluation.ir_metrics import mean_reciprocal_rank, ndcg_at_k, recall_at_k


@dataclass(frozen=True)
class AblationRow:
    strategy: str
    recall_at_k: float
    mrr: float
    ndcg_at_k: float
    evidence_mrr: float
    context_recall: float
    evidence_mrr_by_category: dict[str, float] = field(default_factory=dict)

    def metrics(self) -> dict[str, float]:
        return {
            "recall_at_k": self.recall_at_k,
            "mrr": self.mrr,
            "ndcg_at_k": self.ndcg_at_k,
            "evidence_mrr": self.evidence_mrr,
            "context_recall": self.context_recall,
        }


def ordered_doc_ids(results: list[ScoredChunk]) -> list[str]:
    """Distinct source documents in rank order (summaries count for every doc they cover)."""
    ordered: list[str] = []
    for item in results:
        for doc_id in item.chunk.metadata.get("source_doc_ids", (item.chunk.doc_id,)):
            if doc_id not in ordered:
                ordered.append(doc_id)
    return ordered


def evidence_reciprocal_rank(results: list[ScoredChunk], keywords: list[str]) -> float:
    """1 / rank of the first chunk whose own text contains EVERY expected keyword."""
    needed = [k.lower() for k in keywords]
    for rank, item in enumerate(results, start=1):
        text = item.chunk.content.lower()
        if needed and all(k in text for k in needed):
            return 1.0 / rank
    return 0.0


def context_recall(results: list[ScoredChunk], keywords: list[str]) -> float:
    """Share of expected keywords that appear anywhere in the retrieved chunks."""
    if not keywords:
        return 1.0
    text = " ".join(item.chunk.content.lower() for item in results)
    return sum(1 for k in keywords if k.lower() in text) / len(keywords)


class AblationRunner:
    """Runs every strategy over the same cases (each as the case's own role)."""

    def __init__(
        self, runners: Mapping[str, StrategyRunner], top_k: int = ABLATION_DEFAULT_TOP_K
    ) -> None:
        self._runners = dict(runners)
        self._top_k = top_k

    def run(self, cases: list[dict[str, object]]) -> list[AblationRow]:
        return [self._run_strategy(name, runner, cases) for name, runner in self._runners.items()]

    def _run_strategy(
        self, name: str, runner: StrategyRunner, cases: list[dict[str, object]]
    ) -> AblationRow:
        recalls, mrrs, ndcgs, evidence, coverage = [], [], [], [], []
        by_category: dict[str, list[float]] = {}
        for case in cases:
            principal = UserPrincipal(
                principal_id=f"ablation_{case['case_id']}",
                tenant_id=str(case["tenant_id"]),
                roles=frozenset(case["roles"]),
            )
            results = runner(str(case["question"]), principal, self._top_k)
            expected_docs = set(case["expected_doc_ids"])
            keywords = list(case.get("expected_keywords", []))
            ranked = ordered_doc_ids(results)
            recalls.append(recall_at_k(ranked, expected_docs, self._top_k))
            mrrs.append(mean_reciprocal_rank(ranked, expected_docs))
            ndcgs.append(ndcg_at_k(ranked, expected_docs, self._top_k))
            reciprocal = evidence_reciprocal_rank(results, keywords)
            evidence.append(reciprocal)
            coverage.append(context_recall(results, keywords))
            by_category.setdefault(str(case.get("category", "")), []).append(reciprocal)
        return AblationRow(
            strategy=name,
            recall_at_k=_mean(recalls),
            mrr=_mean(mrrs),
            ndcg_at_k=_mean(ndcgs),
            evidence_mrr=_mean(evidence),
            context_recall=_mean(coverage),
            evidence_mrr_by_category={c: _mean(v) for c, v in sorted(by_category.items())},
        )


def _mean(values: list[float]) -> float:
    return round(fmean(values), METRIC_PRECISION_DIGITS) if values else 0.0
