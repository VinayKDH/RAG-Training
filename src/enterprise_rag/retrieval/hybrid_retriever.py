"""Unified Enterprise Hybrid Retriever (Pre-filtered Dense + BM25 + RRF + Rerank + MMR)."""

from enterprise_rag.constants import (
    DEFAULT_TOP_K_CANDIDATES,
    DEFAULT_TOP_K_FINAL,
    MMR_LAMBDA_DEFAULT,
)
from enterprise_rag.domain.models import ScoredChunk, UserPrincipal
from enterprise_rag.domain.protocols import Embedder, Reranker, VectorRepository
from enterprise_rag.indexing.bm25_index import OkapiBM25Index
from enterprise_rag.retrieval.fusion import reciprocal_rank_fusion
from enterprise_rag.retrieval.reranker import CrossInteractionReranker, maximal_marginal_relevance


class HybridRetriever:
    """Orchestrates multi-query pre-filtered Dense + Sparse retrieval, RRF fusion,
    Cross-Interaction reranking, and Maximal Marginal Relevance diversification.
    """

    def __init__(
        self,
        embedder: Embedder,
        vector_store: VectorRepository,
        bm25_index: OkapiBM25Index,
        reranker: Reranker | None = None,
    ) -> None:
        self._embedder = embedder
        self._vector_store = vector_store
        self._bm25_index = bm25_index
        self._reranker = reranker or CrossInteractionReranker(embedder)

    def retrieve(
        self,
        queries: list[str],
        principal: UserPrincipal,
        top_k_candidates: int = DEFAULT_TOP_K_CANDIDATES,
        top_k_final: int = DEFAULT_TOP_K_FINAL,
        use_reranker: bool = True,
        use_mmr: bool = True,
        mmr_lambda: float = MMR_LAMBDA_DEFAULT,
    ) -> list[ScoredChunk]:
        if not queries:
            return []

        primary_query = queries[0]
        ranked_lists: list[list[ScoredChunk]] = []

        for q in queries:
            q_vec = self._embedder.embed_query(q)
            dense_hits = self._vector_store.search(
                query_vector=q_vec,
                principal=principal,
                top_k=top_k_candidates,
            )
            sparse_hits = self._bm25_index.search(
                query=q,
                principal=principal,
                top_k=top_k_candidates,
            )
            if dense_hits:
                ranked_lists.append(dense_hits)
            if sparse_hits:
                ranked_lists.append(sparse_hits)

        if not ranked_lists:
            return []

        fused = reciprocal_rank_fusion(ranked_lists, top_k=top_k_candidates)

        if use_reranker:
            reranked = self._reranker.rerank(
                query=primary_query,
                candidates=fused,
                top_k=min(len(fused), top_k_candidates),
            )
        else:
            reranked = fused

        if use_mmr and len(reranked) > top_k_final:
            primary_vec = self._embedder.embed_query(primary_query)
            return maximal_marginal_relevance(
                query_vector=primary_vec,
                candidates=reranked,
                embedder=self._embedder,
                top_k=top_k_final,
                lambda_mult=mmr_lambda,
            )

        return reranked[:top_k_final]
