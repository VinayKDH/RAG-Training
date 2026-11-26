"""OpenTelemetry-compatible Span Tracer, Latency Profiler, & Token Cost Estimator."""

import time
from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any

from enterprise_rag.constants import (
    ESTIMATED_EMBEDDING_COST_PER_1K_USD,
    ESTIMATED_INPUT_COST_PER_1K_USD,
    ESTIMATED_OUTPUT_COST_PER_1K_USD,
)
from enterprise_rag.domain.models import TraceSpanRecord


class TelemetryCollector:
    """Collects structured stage spans and aggregates operational SLO metrics."""

    def __init__(self) -> None:
        self._total_requests: int = 0
        self._latencies_ms: list[float] = []
        self._total_cost_usd: float = 0.0

    @contextmanager
    def trace_span(
        self,
        spans_sink: list[TraceSpanRecord],
        name: str,
        **attributes: Any,
    ) -> Iterator[dict[str, Any]]:
        attrs: dict[str, Any] = dict(attributes)
        t0 = time.perf_counter()
        try:
            yield attrs
        finally:
            elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 3)
            spans_sink.append(
                TraceSpanRecord(name=name, duration_ms=elapsed_ms, attributes=attrs)
            )

    def record_request(self, latency_ms: float, cost_usd: float) -> None:
        self._total_requests += 1
        self._latencies_ms.append(latency_ms)
        self._total_cost_usd += cost_usd

    @staticmethod
    def estimate_cost_usd(
        query_text: str,
        context_text: str,
        answer_text: str,
    ) -> float:
        embed_tokens = max(1, len(query_text.split())) * 1.3
        input_tokens = max(1, len((query_text + " " + context_text).split())) * 1.3
        output_tokens = max(1, len(answer_text.split())) * 1.3
        cost = (
            (embed_tokens / 1000.0) * ESTIMATED_EMBEDDING_COST_PER_1K_USD
            + (input_tokens / 1000.0) * ESTIMATED_INPUT_COST_PER_1K_USD
            + (output_tokens / 1000.0) * ESTIMATED_OUTPUT_COST_PER_1K_USD
        )
        return round(cost, 7)

    def summary(self) -> dict[str, float | int]:
        if not self._latencies_ms:
            return {
                "total_requests": 0,
                "p50_latency_ms": 0.0,
                "p95_latency_ms": 0.0,
                "total_estimated_cost_usd": 0.0,
            }
        ordered = sorted(self._latencies_ms)
        p50_idx = int(0.50 * (len(ordered) - 1))
        p95_idx = int(0.95 * (len(ordered) - 1))
        return {
            "total_requests": self._total_requests,
            "p50_latency_ms": round(ordered[p50_idx], 2),
            "p95_latency_ms": round(ordered[p95_idx], 2),
            "total_estimated_cost_usd": round(self._total_cost_usd, 6),
        }
