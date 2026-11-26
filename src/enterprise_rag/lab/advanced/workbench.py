"""Shared, lazily built state behind the advanced lab pages.

The advanced labs need richer data than the base-corpus API engine holds (the handbook, a
poisoned document, deliberately broken chunkers). They therefore get their own isolated
workbench, so resetting or ingesting on the main pages never disturbs them and vice versa.
"""

import threading
from collections.abc import Callable
from functools import wraps

from enterprise_rag.advanced.raptor import ExtractiveSummarizer, RaptorIndex, RaptorTreeBuilder
from enterprise_rag.constants import (
    ADV_ABLATION_TOP_K,
    ADV_DATASET_BOTH,
    ADV_DATASET_GOLDEN,
    ADV_DATASET_SYNTHETIC,
    ADV_INDEXER_PRINCIPAL_ID,
    ADV_STRATEGY_DENSE,
    ADV_STRATEGY_HYBRID,
    ADV_STRATEGY_HYBRID_LATE,
    ADV_STRATEGY_HYBRID_RAPTOR,
    ADV_STRATEGY_LATE,
    ADV_STRATEGY_RRF,
    ADV_STRATEGY_SPARSE,
    ADV_SYNTHETIC_SEED,
    ADV_SYNTHETIC_VARIANTS,
    DEFAULT_TENANT_ID,
    ROLE_ADMIN,
    STRATEGY_DENSE,
    STRATEGY_HYBRID,
    STRATEGY_RRF,
    STRATEGY_SPARSE,
)
from enterprise_rag.domain.models import Chunk, ScoredChunk, UserPrincipal
from enterprise_rag.domain.protocols import StrategyRunner
from enterprise_rag.engine import EnterpriseRAGOrchestrator
from enterprise_rag.evaluation.synthetic import SyntheticTestsetGenerator
from enterprise_rag.ingestion import load_handbook_golden
from enterprise_rag.ingestion.chunkers import FixedTokenChunker
from enterprise_rag.lab.advanced.agent_lab import AgentLab
from enterprise_rag.lab.advanced.capstone_lab import CapstoneLab
from enterprise_rag.lab.advanced.compression_lab import CompressionLab
from enterprise_rag.lab.advanced.context_lab import ContextLab
from enterprise_rag.lab.advanced.engines import build_engine
from enterprise_rag.lab.advanced.evaluation_lab import EvaluationLab
from enterprise_rag.lab.advanced.freshness_lab import FreshnessLab
from enterprise_rag.lab.advanced.raptor_lab import RaptorLab
from enterprise_rag.lab.advanced.security_lab import SecurityLab
from enterprise_rag.lab.retrieval_compare import build_strategy_runners
from enterprise_rag.retrieval.late_interaction import LateInteractionIndex, LateInteractionReranker

GoldenCase = dict[str, object]


def lazy[T](method: Callable[["AdvancedWorkbench"], T]) -> property:
    """Thread-safe, build-once property (several UI requests can arrive together on first load)."""
    slot = f"_lazy_{method.__name__}"

    @wraps(method)
    def getter(self: "AdvancedWorkbench") -> T:
        with self._lock:
            if slot not in self.__dict__:
                self.__dict__[slot] = method(self)
            return self.__dict__[slot]

    return property(getter)


class AdvancedWorkbench:
    """Owns the handbook engine and every index/test set derived from it."""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._engines_by_chunking: dict[tuple[int, int], EnterpriseRAGOrchestrator] = {}

    # ------------------------------------------------------------------ core state
    @lazy
    def engine(self) -> EnterpriseRAGOrchestrator:
        return build_engine()

    @lazy
    def indexer(self) -> UserPrincipal:
        """A principal allowed to read everything, used only to enumerate the corpus."""
        return UserPrincipal(
            principal_id=ADV_INDEXER_PRINCIPAL_ID,
            tenant_id=DEFAULT_TENANT_ID,
            roles=frozenset({ROLE_ADMIN}),
        )

    @lazy
    def chunks(self) -> list[Chunk]:
        return sorted(self.engine.vector_store.all_authorized_chunks(self.indexer), key=lambda c: c.chunk_id)

    @lazy
    def late_index(self) -> LateInteractionIndex:
        index = LateInteractionIndex(self.engine.embedder)
        index.upsert(self.chunks)
        return index

    @lazy
    def raptor_index(self) -> RaptorIndex:
        builder = RaptorTreeBuilder(self.engine.embedder, ExtractiveSummarizer(self.engine.embedder))
        return builder.build(self.chunks)

    @lazy
    def late_reranker(self) -> LateInteractionReranker:
        return LateInteractionReranker(self.engine.embedder)

    # ------------------------------------------------------------------ evaluation data
    @lazy
    def golden_cases(self) -> list[GoldenCase]:
        return list(load_handbook_golden())

    @lazy
    def synthetic_cases(self) -> list[GoldenCase]:
        generated = SyntheticTestsetGenerator(seed=ADV_SYNTHETIC_SEED).generate(
            self.chunks, variants=ADV_SYNTHETIC_VARIANTS
        )
        return [case.to_golden() for case in generated]

    def cases_for(self, dataset: str) -> list[GoldenCase]:
        if dataset == ADV_DATASET_GOLDEN:
            return self.golden_cases
        if dataset == ADV_DATASET_SYNTHETIC:
            return self.synthetic_cases
        if dataset == ADV_DATASET_BOTH:
            return self.golden_cases + self.synthetic_cases
        raise ValueError(f"unknown dataset: {dataset}")

    # ------------------------------------------------------------------ retrieval strategies
    def strategy_runners(self, engine: EnterpriseRAGOrchestrator | None = None) -> dict[str, StrategyRunner]:
        """Every retrieval strategy the labs compare, keyed by id."""
        target = engine or self.engine
        base = build_strategy_runners(target)
        late_index = LateInteractionIndex(target.embedder)
        late_index.upsert(target.vector_store.all_authorized_chunks(self.indexer))
        reranker = LateInteractionReranker(target.embedder)

        def late(query: str, principal: UserPrincipal, top_k: int) -> list[ScoredChunk]:
            return late_index.search(query, principal, top_k)

        def hybrid_late(query: str, principal: UserPrincipal, top_k: int) -> list[ScoredChunk]:
            candidates = base[STRATEGY_HYBRID](query, principal, top_k * 4)
            return reranker.rerank(query, candidates, top_k)

        raptor_index = (
            self.raptor_index
            if target is self.engine
            else RaptorTreeBuilder(target.embedder, ExtractiveSummarizer(target.embedder)).build(
                target.vector_store.all_authorized_chunks(self.indexer)
            )
        )

        def hybrid_raptor(query: str, principal: UserPrincipal, top_k: int) -> list[ScoredChunk]:
            leaves = base[STRATEGY_HYBRID](query, principal, top_k)
            return raptor_index.search_with_leaves(query, principal, leaves, top_k)

        return {
            ADV_STRATEGY_DENSE: base[STRATEGY_DENSE],
            ADV_STRATEGY_SPARSE: base[STRATEGY_SPARSE],
            ADV_STRATEGY_RRF: base[STRATEGY_RRF],
            ADV_STRATEGY_HYBRID: base[STRATEGY_HYBRID],
            ADV_STRATEGY_LATE: late,
            ADV_STRATEGY_HYBRID_LATE: hybrid_late,
            ADV_STRATEGY_HYBRID_RAPTOR: hybrid_raptor,
        }

    @lazy
    def shared_runners(self) -> dict[str, StrategyRunner]:
        return self.strategy_runners()

    def engine_with_chunk_size(self, chunk_size: int, overlap: int) -> EnterpriseRAGOrchestrator:
        """Engine whose chunker was changed to fixed-size windows (the "experiment" in the gate lab)."""
        key = (chunk_size, overlap)
        with self._lock:
            if key not in self._engines_by_chunking:
                self._engines_by_chunking[key] = build_engine(
                    FixedTokenChunker(chunk_size=chunk_size, chunk_overlap=overlap)
                )
            return self._engines_by_chunking[key]

    @property
    def top_k(self) -> int:
        return ADV_ABLATION_TOP_K

    # ------------------------------------------------------------------ sub-labs
    @lazy
    def compression(self) -> CompressionLab:
        return CompressionLab(self)

    @lazy
    def context(self) -> ContextLab:
        return ContextLab(self)

    @lazy
    def raptor(self) -> RaptorLab:
        return RaptorLab(self)

    @lazy
    def agent(self) -> AgentLab:
        return AgentLab(self)

    @lazy
    def evaluation(self) -> EvaluationLab:
        return EvaluationLab(self)

    @lazy
    def freshness(self) -> FreshnessLab:
        return FreshnessLab(self)

    @lazy
    def security(self) -> SecurityLab:
        return SecurityLab(self)

    @lazy
    def capstone(self) -> CapstoneLab:
        return CapstoneLab(self)
