"""CI quality gate: fail the build when retrieval quality drops against a stored baseline."""

import json
from dataclasses import dataclass
from pathlib import Path

from enterprise_rag.constants import DEFAULT_ENCODING, GATE_DEFAULT_TOLERANCE


@dataclass(frozen=True)
class GateResult:
    passed: bool
    deltas: dict[str, float]
    failures: list[str]


class RegressionGate:
    """Higher-is-better metrics may dip by at most `tolerance` (absolute) versus baseline.

    A tolerance above zero absorbs harmless noise (a re-ordered tie) while still catching
    real regressions such as a chunk-size change that quietly halves recall.
    """

    def __init__(self, tolerance: float = GATE_DEFAULT_TOLERANCE) -> None:
        self._tolerance = tolerance

    def check(self, baseline: dict[str, float], candidate: dict[str, float]) -> GateResult:
        deltas: dict[str, float] = {}
        failures: list[str] = []
        for metric, base_value in baseline.items():
            new_value = candidate.get(metric)
            if new_value is None:
                failures.append(f"{metric}: missing from candidate run")
                continue
            deltas[metric] = round(new_value - base_value, 4)
            if new_value < base_value - self._tolerance:
                failures.append(
                    f"{metric}: {base_value:.4f} -> {new_value:.4f} "
                    f"(drop {base_value - new_value:.4f} > tolerance {self._tolerance})"
                )
        return GateResult(passed=not failures, deltas=deltas, failures=failures)

    @staticmethod
    def save_baseline(path: Path, metrics: dict[str, float]) -> None:
        path.write_text(json.dumps(metrics, indent=2, sort_keys=True), encoding=DEFAULT_ENCODING)

    @staticmethod
    def load_baseline(path: Path) -> dict[str, float]:
        loaded: dict[str, float] = json.loads(path.read_text(encoding=DEFAULT_ENCODING))
        return loaded
