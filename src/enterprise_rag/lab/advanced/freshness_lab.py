"""Lab 11b as a service: supersession and recency decay, evaluated per reader."""

from dataclasses import dataclass
from datetime import date
from functools import cached_property
from typing import TYPE_CHECKING

from enterprise_rag.constants import (
    ADV_FRESHNESS_SCENARIO_HANDBOOK,
    ADV_FRESHNESS_SCENARIO_RESTRICTED,
    ADV_FRESHNESS_TODAY,
    ADV_FRESHNESS_TOP_K,
    ADV_RESTRICTED_BODY_TEMPLATE,
    ADV_RESTRICTED_CLASSIFICATION,
    ADV_RESTRICTED_NEW_DATE,
    ADV_RESTRICTED_NEW_DOC_ID,
    ADV_RESTRICTED_NEW_ROLES,
    ADV_RESTRICTED_NEW_TEXT,
    ADV_RESTRICTED_OLD_DATE,
    ADV_RESTRICTED_OLD_DOC_ID,
    ADV_RESTRICTED_OLD_ROLES,
    ADV_RESTRICTED_OLD_TEXT,
    DEFAULT_TENANT_ID,
    FRESHNESS_RECENCY_WEIGHT,
    LAB_EXCERPT_CHARS,
    METADATA_EFFECTIVE_DATE,
    METADATA_SUPERSEDES,
)
from enterprise_rag.domain.models import AccessControlPolicy, Document, ScoredChunk, UserPrincipal
from enterprise_rag.engine import EnterpriseRAGOrchestrator
from enterprise_rag.retrieval.freshness import FreshnessPolicy

if TYPE_CHECKING:
    from enterprise_rag.lab.advanced.workbench import AdvancedWorkbench


class UnknownScenarioError(ValueError):
    """Raised for a freshness scenario id the lab does not define."""


@dataclass(frozen=True)
class FreshHit:
    rank: int
    chunk_id: str
    doc_id: str
    title: str
    effective_date: str | None
    supersedes: str | None
    score: float
    excerpt: str


@dataclass(frozen=True)
class FreshnessResult:
    scenario_id: str
    question: str
    today: date
    recency_weight: float
    before: list[FreshHit]
    after: list[FreshHit]
    removed_doc_ids: list[str]
    superseded_doc_ids: list[str]


def _hits(scored: list[ScoredChunk]) -> list[FreshHit]:
    return [
        FreshHit(
            rank=position,
            chunk_id=item.chunk.chunk_id,
            doc_id=item.chunk.doc_id,
            title=item.chunk.title,
            effective_date=item.chunk.metadata.get(METADATA_EFFECTIVE_DATE),
            supersedes=item.chunk.metadata.get(METADATA_SUPERSEDES),
            score=round(item.score, 4),
            excerpt=item.chunk.content[:LAB_EXCERPT_CHARS].replace("\n", " "),
        )
        for position, item in enumerate(scored, start=1)
    ]


class FreshnessLab:
    def __init__(self, workbench: "AdvancedWorkbench") -> None:
        self._wb = workbench

    @cached_property
    def _restricted_engine(self) -> EnterpriseRAGOrchestrator:
        def document(doc_id: str, text: str, roles: frozenset[str], effective: str, **extra: str) -> Document:
            return Document(
                doc_id=doc_id,
                title=doc_id,
                content=ADV_RESTRICTED_BODY_TEMPLATE.format(text=text),
                acl=AccessControlPolicy(DEFAULT_TENANT_ID, ADV_RESTRICTED_CLASSIFICATION, roles),
                metadata={METADATA_EFFECTIVE_DATE: effective, **extra},
            )

        engine = EnterpriseRAGOrchestrator()
        engine.ingest(
            [
                document(
                    ADV_RESTRICTED_OLD_DOC_ID, ADV_RESTRICTED_OLD_TEXT, ADV_RESTRICTED_OLD_ROLES, ADV_RESTRICTED_OLD_DATE
                ),
                document(
                    ADV_RESTRICTED_NEW_DOC_ID,
                    ADV_RESTRICTED_NEW_TEXT,
                    ADV_RESTRICTED_NEW_ROLES,
                    ADV_RESTRICTED_NEW_DATE,
                    **{METADATA_SUPERSEDES: ADV_RESTRICTED_OLD_DOC_ID},
                ),
            ]
        )
        return engine

    def run(
        self,
        scenario_id: str,
        question: str,
        principal: UserPrincipal,
        recency_weight: float = FRESHNESS_RECENCY_WEIGHT,
    ) -> FreshnessResult:
        if scenario_id == ADV_FRESHNESS_SCENARIO_HANDBOOK:
            engine = self._wb.engine
        elif scenario_id == ADV_FRESHNESS_SCENARIO_RESTRICTED:
            engine = self._restricted_engine
        else:
            raise UnknownScenarioError(scenario_id)
        before = engine.hybrid_retriever.retrieve([question], principal, top_k_final=ADV_FRESHNESS_TOP_K)
        readable = engine.vector_store.all_authorized_chunks(principal)
        policy = FreshnessPolicy.from_authorized_chunks(readable, recency_weight=recency_weight)
        after = policy.apply(before, ADV_FRESHNESS_TODAY)
        kept = {item.chunk.doc_id for item in after}
        superseded = sorted(
            {str(c.metadata[METADATA_SUPERSEDES]) for c in readable if c.metadata.get(METADATA_SUPERSEDES)}
        )
        return FreshnessResult(
            scenario_id=scenario_id,
            question=question,
            today=ADV_FRESHNESS_TODAY,
            recency_weight=recency_weight,
            before=_hits(before),
            after=_hits(after),
            removed_doc_ids=sorted({item.chunk.doc_id for item in before} - kept),
            superseded_doc_ids=superseded,
        )


__all__ = ["FreshHit", "FreshnessLab", "FreshnessResult", "UnknownScenarioError"]
