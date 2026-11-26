"""Side-by-side retrieval lanes (dense / BM25 / RRF / full hybrid / graph) for one query."""

import time
from dataclasses import dataclass

from enterprise_rag.constants import (
    LAB_COMPARE_TOP_K_DEFAULT,
    LAB_EXCERPT_CHARS,
    LAB_RETRIEVAL_STRATEGIES,
    STRATEGY_DENSE,
    STRATEGY_GRAPH,
    STRATEGY_HYBRID,
    STRATEGY_RRF,
    STRATEGY_SPARSE,
)
from enterprise_rag.domain.models import ScoredChunk, UserPrincipal
from enterprise_rag.domain.protocols import StrategyRunner
from enterprise_rag.engine import EnterpriseRAGOrchestrator
from enterprise_rag.retrieval.fusion import reciprocal_rank_fusion


@dataclass(frozen=True)
class RankedHit:
    rank: int
    chunk_id: str
    doc_id: str
    title: str
    section_path: str
    score: float
    excerpt: str


@dataclass(frozen=True)
class LaneResult:
    strategy_id: str
    label: str
    description: str
    latency_ms: float
    hits: list[RankedHit]


@dataclass(frozen=True)
class ComparisonResult:
    query: str
    sanitized_query: str
    blocked: bool
    guardrail_flags: list[str]
    lanes: list[LaneResult]


def to_ranked_hits(scored: list[ScoredChunk]) -> list[RankedHit]:
    return [
        RankedHit(
            rank=position,
            chunk_id=item.chunk.chunk_id,
            doc_id=item.chunk.doc_id,
            title=item.chunk.title,
            section_path=item.chunk.section_path,
            score=round(item.score, 4),
            excerpt=item.chunk.content[:LAB_EXCERPT_CHARS].replace("\n", " "),
        )
        for position, item in enumerate(scored, start=1)
    ]



def build_strategy_runners(engine: EnterpriseRAGOrchestrator) -> dict[str, StrategyRunner]:
    """One callable per retrieval strategy, all going through the authorised stores."""

    def dense(query: str, principal: UserPrincipal, top_k: int) -> list[ScoredChunk]:
        return engine.vector_store.search(engine.embedder.embed_query(query), principal, top_k)

    def sparse(query: str, principal: UserPrincipal, top_k: int) -> list[ScoredChunk]:
        return engine.bm25_index.search(query, principal, top_k)

    def rrf(query: str, principal: UserPrincipal, top_k: int) -> list[ScoredChunk]:
        lists = [lst for lst in (dense(query, principal, top_k), sparse(query, principal, top_k)) if lst]
        return reciprocal_rank_fusion(lists, top_k=top_k)

    def hybrid(query: str, principal: UserPrincipal, top_k: int) -> list[ScoredChunk]:
        return engine.hybrid_retriever.retrieve([query], principal, top_k_final=top_k)

    def graph(query: str, principal: UserPrincipal, top_k: int) -> list[ScoredChunk]:
        return engine.graph_rag.retrieve_graph_context(query, principal, top_k=top_k)[0]

    return {
        STRATEGY_DENSE: dense,
        STRATEGY_SPARSE: sparse,
        STRATEGY_RRF: rrf,
        STRATEGY_HYBRID: hybrid,
        STRATEGY_GRAPH: graph,
    }


class RetrievalComparator:
    """Runs each retrieval strategy independently under the caller's access rights.

    All lanes go through the same authorized stores, so the comparison can never show
    a learner anything the real query path would hide.
    """

    def __init__(self, engine: EnterpriseRAGOrchestrator) -> None:
        self._engine = engine

    def compare(
        self,
        question: str,
        principal: UserPrincipal,
        top_k: int = LAB_COMPARE_TOP_K_DEFAULT,
    ) -> ComparisonResult:
        inspection = self._engine.guardrails.inspect_query(question)
        if inspection.blocked:
            return ComparisonResult(
                query=question,
                sanitized_query=inspection.sanitized_text,
                blocked=True,
                guardrail_flags=inspection.triggered_rules,
                lanes=[],
            )

        query = inspection.sanitized_text
        runners = build_strategy_runners(self._engine)

        lanes: list[LaneResult] = []
        for meta in LAB_RETRIEVAL_STRATEGIES:
            strategy_id = meta["strategy_id"]
            started = time.perf_counter()
            scored = runners[strategy_id](query, principal, top_k)[:top_k]
            elapsed = round((time.perf_counter() - started) * 1000.0, 2)
            lanes.append(
                LaneResult(
                    strategy_id=strategy_id,
                    label=meta["label"],
                    description=meta["description"],
                    latency_ms=elapsed,
                    hits=to_ranked_hits(scored),
                )
            )
        return ComparisonResult(
            query=question,
            sanitized_query=query,
            blocked=False,
            guardrail_flags=inspection.triggered_rules,
            lanes=lanes,
        )
