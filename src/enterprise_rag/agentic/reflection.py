"""Self-RAG-style reflection: the system critiques its own retrieval and answer.

Self-RAG (Asai et al.) trains a model to emit special "reflection tokens". The same four
judgements can be produced by any grader, which is what this class does with transparent
heuristics so learners can inspect every decision:

    Retrieve  - is retrieval needed for this question at all?
    IsRel     - is each retrieved passage relevant?
    IsSup     - is the answer supported by the passages (fully / partially / not)?
    IsUse     - is the answer useful to the asker (1-5)?
"""

from dataclasses import dataclass

from enterprise_rag.agentic.router import QueryRouter
from enterprise_rag.constants import (
    INSUFFICIENT_CONTEXT_PREFIX,
    REFLECTION_ACCEPT_MIN_UTILITY,
    REFLECTION_PARTIAL_SUPPORT_THRESHOLD,
    REFLECTION_RELEVANCE_COVERAGE,
    REFLECTION_UTILITY_MAX,
    ROUTE_CALCULATE,
    ROUTE_CHITCHAT,
    SUPPORT_FULLY,
    SUPPORT_NONE,
    SUPPORT_PARTIALLY,
)
from enterprise_rag.context.attribution import CitationVerifier
from enterprise_rag.domain.models import ScoredChunk
from enterprise_rag.retrieval.tokens import content_tokens


@dataclass(frozen=True)
class ReflectionTokens:
    retrieve: bool
    relevant: list[bool]
    support: str
    utility: int

    @property
    def accepted(self) -> bool:
        return self.support != SUPPORT_NONE and self.utility >= REFLECTION_ACCEPT_MIN_UTILITY


class SelfReflector:
    def __init__(
        self, router: QueryRouter | None = None, verifier: CitationVerifier | None = None
    ) -> None:
        self._router = router or QueryRouter()
        self._verifier = verifier or CitationVerifier()

    def should_retrieve(self, question: str) -> bool:
        return self._router.route(question).route not in {ROUTE_CHITCHAT, ROUTE_CALCULATE}

    def grade_relevance(self, question: str, chunks: list[ScoredChunk]) -> list[bool]:
        wanted = content_tokens(question)
        if not wanted:
            return [False] * len(chunks)
        return [
            len(wanted & content_tokens(c.chunk.content)) / len(wanted)
            >= REFLECTION_RELEVANCE_COVERAGE
            for c in chunks
        ]

    def grade_support(self, answer: str, chunks: list[ScoredChunk]) -> str:
        report = self._verifier.verify(answer, chunks)
        if not report.sentences:
            return SUPPORT_NONE
        if report.citation_recall == 1.0:
            return SUPPORT_FULLY
        if report.citation_recall >= REFLECTION_PARTIAL_SUPPORT_THRESHOLD:
            return SUPPORT_PARTIALLY
        return SUPPORT_NONE

    def grade_utility(self, question: str, answer: str) -> int:
        if answer.startswith(INSUFFICIENT_CONTEXT_PREFIX):
            return 1
        wanted = content_tokens(question)
        if not wanted:
            return 1
        coverage = len(wanted & content_tokens(answer)) / len(wanted)
        scaled = 1 + round((REFLECTION_UTILITY_MAX - 1) * coverage)
        return max(1, min(REFLECTION_UTILITY_MAX, scaled))

    def reflect(self, question: str, answer: str, chunks: list[ScoredChunk]) -> ReflectionTokens:
        return ReflectionTokens(
            retrieve=self.should_retrieve(question),
            relevant=self.grade_relevance(question, chunks),
            support=self.grade_support(answer, chunks),
            utility=self.grade_utility(question, answer),
        )
