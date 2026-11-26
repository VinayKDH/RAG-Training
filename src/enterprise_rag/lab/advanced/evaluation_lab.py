"""Lab 11 as a service: retrieval ablations and the CI regression gate."""

from dataclasses import dataclass
from functools import cached_property
from typing import TYPE_CHECKING

from enterprise_rag.constants import (
    ADV_GATE_DOCUMENT_METRICS,
    ADV_STRATEGIES,
    ADV_STRATEGY_HYBRID,
)
from enterprise_rag.evaluation.ablation import AblationRow, AblationRunner
from enterprise_rag.evaluation.regression_gate import GateResult, RegressionGate

if TYPE_CHECKING:
    from enterprise_rag.lab.advanced.workbench import AdvancedWorkbench

_STRATEGY_IDS = {meta["strategy_id"] for meta in ADV_STRATEGIES}


class UnknownStrategyError(ValueError):
    """Raised when an ablation names a retrieval strategy the lab does not offer."""


@dataclass(frozen=True)
class AblationReport:
    dataset: str
    case_count: int
    top_k: int
    rows: list[AblationRow]
    categories: list[str]


@dataclass(frozen=True)
class GateReport:
    chunk_size: int
    chunk_overlap: int
    tolerance: float
    baseline_chunk_count: int
    candidate_chunk_count: int
    baseline: dict[str, float]
    candidate: dict[str, float]
    document_level: GateResult
    full: GateResult


class EvaluationLab:
    def __init__(self, workbench: "AdvancedWorkbench") -> None:
        self._wb = workbench
        self._ablation_cache: dict[tuple[str, tuple[str, ...]], AblationReport] = {}

    def ablation(self, dataset: str, strategies: list[str]) -> AblationReport:
        unknown = [name for name in strategies if name not in _STRATEGY_IDS]
        if unknown:
            raise UnknownStrategyError(", ".join(unknown))
        key = (dataset, tuple(strategies))
        if key not in self._ablation_cache:
            cases = self._wb.cases_for(dataset)
            runners = {name: self._wb.shared_runners[name] for name in strategies}
            rows = AblationRunner(runners, top_k=self._wb.top_k).run(cases)
            categories = sorted({c for row in rows for c in row.evidence_mrr_by_category})
            self._ablation_cache[key] = AblationReport(dataset, len(cases), self._wb.top_k, rows, categories)
        return self._ablation_cache[key]

    @cached_property
    def _baseline(self) -> tuple[dict[str, float], int]:
        metrics = self._evaluate_hybrid(self._wb.engine)
        return metrics, len(self._wb.chunks)

    def gate(self, chunk_size: int, chunk_overlap: int, tolerance: float) -> GateReport:
        baseline, baseline_chunks = self._baseline
        engine = self._wb.engine_with_chunk_size(chunk_size, chunk_overlap)
        candidate = self._evaluate_hybrid(engine)
        gate = RegressionGate(tolerance)
        doc_only = {k: v for k, v in baseline.items() if k in ADV_GATE_DOCUMENT_METRICS}
        return GateReport(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            tolerance=tolerance,
            baseline_chunk_count=baseline_chunks,
            candidate_chunk_count=len(engine.vector_store.all_authorized_chunks(self._wb.indexer)),
            baseline=baseline,
            candidate=candidate,
            document_level=gate.check(doc_only, candidate),
            full=gate.check(baseline, candidate),
        )

    def _evaluate_hybrid(self, engine) -> dict[str, float]:
        runner = self._wb.strategy_runners(engine)[ADV_STRATEGY_HYBRID]
        row = AblationRunner({ADV_STRATEGY_HYBRID: runner}, top_k=self._wb.top_k).run(self._wb.golden_cases)[0]
        return row.metrics()
