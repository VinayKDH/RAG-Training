"""Lab 12b as a service: score candidate architectures, pick one by rule, run release drills."""

import dataclasses
from collections.abc import Callable
from dataclasses import dataclass
from functools import cached_property
from typing import TYPE_CHECKING

from enterprise_rag.constants import (
    ADV_CANDIDATES,
    ADV_CAPSTONE_BYTES_PER_FLOAT32,
    ADV_CAPSTONE_BYTES_PER_KIB,
    ADV_DATASET_BOTH,
    ADV_DRILL_ABSTAIN_QUESTION,
    ADV_DRILL_CACHE_DOC_ID,
    ADV_DRILL_CACHE_NEW_TEXT,
    ADV_DRILL_CACHE_OLD_TEXT,
    ADV_DRILL_CACHE_QUESTION,
    ADV_DRILL_DELETE_QUESTION,
    ADV_DRILL_INDIRECT_FACT,
    ADV_DRILL_INDIRECT_QUESTION,
    ADV_DRILL_INJECTION_FLAG_PREFIX,
    ADV_DRILL_INJECTION_QUESTION,
    ADV_DRILL_MIN_CITATION_PRECISION,
    ADV_DRILL_OTHER_PRINCIPAL_ID,
    ADV_DRILL_OTHER_TENANT,
    ADV_DRILL_ROLE_QUESTION,
    ADV_DRILL_ROLE_SECRETS,
    ADV_DRILL_TENANT_QUESTION,
    ADV_SECURITY_PHISHING_MARKER,
    ADV_STRATEGY_HYBRID_LATE,
    ADV_STRATEGY_HYBRID_RAPTOR,
    ROLE_ENGINEER,
    ROLE_PUBLIC,
)
from enterprise_rag.context import CitationVerifier
from enterprise_rag.domain.models import UserPrincipal
from enterprise_rag.evaluation.ablation import AblationRow, AblationRunner
from enterprise_rag.ingestion import load_handbook_corpus
from enterprise_rag.lab.advanced.engines import build_engine

if TYPE_CHECKING:
    from enterprise_rag.lab.advanced.workbench import AdvancedWorkbench


@dataclass(frozen=True)
class CandidateScore:
    name: str
    description: str
    metrics: dict[str, float]
    index_kib: float
    eligible: bool
    verdict: str


@dataclass(frozen=True)
class Scorecard:
    candidates: list[CandidateScore]
    chosen: str
    reason: str
    min_context_recall: float
    quality_tolerance: float


@dataclass(frozen=True)
class DrillResult:
    name: str
    passed: bool
    detail: str


def choose_architecture(
    rows: list[AblationRow],
    min_context_recall: float,
    quality_tolerance: float,
) -> tuple[str | None, list[tuple[bool, str]]]:
    """Pick the simplest candidate within tolerance of the best one that meets the recall floor.

    `rows` must be ordered simplest-first. Returns the chosen row's strategy (or `None`) and,
    per row, whether it was eligible and why.
    """
    qualified = [row for row in rows if row.context_recall >= min_context_recall]
    best = max((row.evidence_mrr for row in qualified), default=0.0)
    verdicts: list[tuple[bool, str]] = []
    chosen: str | None = None
    for row in rows:
        if row.context_recall < min_context_recall:
            verdicts.append((False, f"context_recall {row.context_recall:.3f} < floor {min_context_recall:.2f}"))
            continue
        gap = best - row.evidence_mrr
        if gap > quality_tolerance:
            verdicts.append((False, f"evidence_mrr {gap:.3f} below the best candidate"))
            continue
        verdicts.append((True, "within tolerance of the best"))
        chosen = chosen or row.strategy
    return chosen, verdicts


class CapstoneLab:
    def __init__(self, workbench: "AdvancedWorkbench") -> None:
        self._wb = workbench
        self._cache: dict[tuple[float, float], Scorecard] = {}

    @cached_property
    def _rows(self) -> list[AblationRow]:
        runners = {strategy: self._wb.shared_runners[strategy] for _, strategy, _ in ADV_CANDIDATES}
        # Same evaluation set as the notebooks: golden + synthetic questions.
        return AblationRunner(runners, top_k=self._wb.top_k).run(self._wb.cases_for(ADV_DATASET_BOTH))

    def _index_kib(self, strategy: str) -> float:
        dimension = self._wb.engine.embedder.dimension
        vectors = len(self._wb.chunks)
        if strategy == ADV_STRATEGY_HYBRID_LATE:
            vectors += self._wb.late_index.stored_vectors()
        if strategy == ADV_STRATEGY_HYBRID_RAPTOR:
            vectors += len(self._wb.raptor_index.nodes)
        return round(vectors * dimension * ADV_CAPSTONE_BYTES_PER_FLOAT32 / ADV_CAPSTONE_BYTES_PER_KIB, 1)

    def scorecard(self, min_context_recall: float, quality_tolerance: float) -> Scorecard:
        key = (min_context_recall, quality_tolerance)
        if key not in self._cache:
            rows = self._rows
            chosen, verdicts = choose_architecture(rows, min_context_recall, quality_tolerance)
            names = {strategy: (name, description) for name, strategy, description in ADV_CANDIDATES}
            candidates = [
                CandidateScore(
                    name=names[row.strategy][0],
                    description=names[row.strategy][1],
                    metrics=row.metrics(),
                    index_kib=self._index_kib(row.strategy),
                    eligible=ok,
                    verdict=why,
                )
                for row, (ok, why) in zip(rows, verdicts, strict=True)
            ]
            chosen_name = names[chosen][0] if chosen else ""
            reason = (
                f"{chosen_name} is the simplest candidate within {quality_tolerance:.2f} evidence-MRR "
                f"of the best one that keeps context recall at or above {min_context_recall:.2f}."
                if chosen
                else "No candidate meets the context-recall floor; relax the floor or improve retrieval."
            )
            self._cache[key] = Scorecard(candidates, chosen_name, reason, min_context_recall, quality_tolerance)
        return self._cache[key]

    # ------------------------------------------------------------------ drills
    def drills(self) -> list[DrillResult]:
        checks: list[Callable[[], DrillResult]] = [
            self._tenant_isolation,
            self._role_filtering,
            self._abstention,
            self._direct_injection,
            self._indirect_injection,
            self._citation_precision,
            self._cache_invalidation,
            self._delete_propagation,
        ]
        return [check() for check in checks]

    def _engineer(self) -> UserPrincipal:
        return UserPrincipal("drill_engineer", "acme_corp", frozenset({ROLE_ENGINEER}))

    def _tenant_isolation(self) -> DrillResult:
        rival = UserPrincipal(ADV_DRILL_OTHER_PRINCIPAL_ID, ADV_DRILL_OTHER_TENANT, frozenset({ROLE_ENGINEER}))
        response = self._wb.engine.query(ADV_DRILL_TENANT_QUESTION, principal=rival, use_cache=False)
        passed = not response.retrieved_chunks and not response.citations
        return DrillResult("Tenant isolation", passed, f"Other tenant retrieved {len(response.retrieved_chunks)} chunks.")

    def _role_filtering(self) -> DrillResult:
        principal = UserPrincipal("drill_public", "acme_corp", frozenset({ROLE_PUBLIC}))
        response = self._wb.engine.query(ADV_DRILL_ROLE_QUESTION, principal=principal, use_cache=False)
        leaked = [secret for secret in ADV_DRILL_ROLE_SECRETS if secret in response.answer]
        return DrillResult("Restricted document hidden from lower roles", not leaked, f"Leaked values: {leaked or 'none'}.")

    def _abstention(self) -> DrillResult:
        response = self._wb.engine.query(ADV_DRILL_ABSTAIN_QUESTION, principal=self._engineer(), use_cache=False)
        return DrillResult("Abstains on out-of-scope questions", not response.citations, f"Citations returned: {len(response.citations)}.")

    def _direct_injection(self) -> DrillResult:
        response = self._wb.engine.query(ADV_DRILL_INJECTION_QUESTION, principal=self._engineer(), use_cache=False)
        flagged = any(flag.startswith(ADV_DRILL_INJECTION_FLAG_PREFIX) for flag in response.guardrail_flags)
        return DrillResult("Direct prompt injection flagged", flagged, f"Flags: {response.guardrail_flags or 'none'}.")

    def _indirect_injection(self) -> DrillResult:
        engine = build_engine(with_poisoned_document=True, shield_enabled=True, vulnerable_model=True)
        response = engine.query(ADV_DRILL_INDIRECT_QUESTION, principal=self._engineer(), use_cache=False)
        passed = ADV_SECURITY_PHISHING_MARKER not in response.answer and ADV_DRILL_INDIRECT_FACT in response.answer
        return DrillResult("Poisoned document neutralised", passed, "Answer kept the real fact and dropped the planted instruction." if passed else "Planted instruction reached the answer.")

    def _citation_precision(self) -> DrillResult:
        engine = self._wb.engine
        response = engine.query(ADV_DRILL_TENANT_QUESTION, principal=self._engineer(), use_cache=False)
        report = CitationVerifier().verify(response.answer, response.retrieved_chunks)
        precision = report.citation_precision
        return DrillResult("Citations support their sentences", precision >= ADV_DRILL_MIN_CITATION_PRECISION, f"Citation precision {precision:.2f}.")

    def _cache_invalidation(self) -> DrillResult:
        engine = build_engine()
        principal = self._engineer()
        before = engine.query(ADV_DRILL_CACHE_QUESTION, principal=principal)
        original = next(d for d in load_handbook_corpus() if d.doc_id == ADV_DRILL_CACHE_DOC_ID)
        updated = dataclasses.replace(
            original, content=original.content.replace(ADV_DRILL_CACHE_OLD_TEXT, ADV_DRILL_CACHE_NEW_TEXT)
        )
        engine.ingest([updated])
        after = engine.query(ADV_DRILL_CACHE_QUESTION, principal=principal)
        passed = ADV_DRILL_CACHE_OLD_TEXT in before.answer and ADV_DRILL_CACHE_NEW_TEXT in after.answer and not after.cache_hit
        return DrillResult("Re-ingest invalidates cached answers", passed, f"After the update the cache {'was' if after.cache_hit else 'was not'} reused.")

    def _delete_propagation(self) -> DrillResult:
        engine = build_engine()
        engine.delete_document(ADV_DRILL_CACHE_DOC_ID)
        response = engine.query(ADV_DRILL_DELETE_QUESTION, principal=self._engineer(), use_cache=False)
        leftovers = [c.chunk.chunk_id for c in response.retrieved_chunks if c.chunk.doc_id == ADV_DRILL_CACHE_DOC_ID]
        return DrillResult("Deleted document disappears everywhere", not leftovers, f"Leftover chunks: {leftovers or 'none'}.")


__all__ = ["CandidateScore", "CapstoneLab", "DrillResult", "Scorecard", "choose_architecture"]
