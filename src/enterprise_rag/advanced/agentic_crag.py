"""Agentic Corrective RAG (CRAG) & Self-Reflective State Machine."""

from dataclasses import dataclass

from enterprise_rag.advanced.graph_rag import EnterpriseGraphRAG
from enterprise_rag.constants import (
    CRAG_AMBIGUOUS_THRESHOLD,
    CRAG_MAX_REWRITE_ATTEMPTS,
    CRAG_RELEVANCE_PASS_THRESHOLD,
    CRAG_REWRITE_PROMPT_TEMPLATE,
    CRAG_STATUS_ABSTAINED,
    CRAG_STATUS_AMBIGUOUS_REWRITTEN,
    CRAG_STATUS_CORRECT,
    DEFAULT_TOP_K_FINAL,
)
from enterprise_rag.domain.models import ScoredChunk, UserPrincipal
from enterprise_rag.domain.protocols import LLMProvider
from enterprise_rag.retrieval.fusion import reciprocal_rank_fusion
from enterprise_rag.retrieval.hybrid_retriever import HybridRetriever
from enterprise_rag.retrieval.query_transform import QueryTransformer


@dataclass
class CRAGExecutionResult:
    """State snapshot emitted by the Corrective RAG state machine."""

    chunks: list[ScoredChunk]
    status: str
    rewritten_queries: list[str]
    graph_entities: list[str]


class CorrectiveRAGEngine:
    """Stateful Agentic Retrieval Loop (Route -> Retrieve -> Grade -> Rewrite -> Fuse).

    Implements the Corrective RAG (Yan et al.) + GraphRAG hybrid architecture:
    1. Retrieves Hybrid (Dense + BM25 + Reranked) and Graph (PPR multi-hop) candidates.
    2. Grades top-chunk confidence against `CRAG_RELEVANCE_PASS_THRESHOLD`.
    3. If confidence is low/ambiguous, triggers iterative query rewriting + multi-query expansion.
    4. If evidence remains below `CRAG_AMBIGUOUS_THRESHOLD`, safely abstains instead of hallucinating.
    """

    def __init__(
        self,
        hybrid_retriever: HybridRetriever,
        graph_rag: EnterpriseGraphRAG,
        llm: LLMProvider,
        query_transformer: QueryTransformer | None = None,
    ) -> None:
        self._hybrid = hybrid_retriever
        self._graph = graph_rag
        self._llm = llm
        self._transformer = query_transformer or QueryTransformer(llm)

    def execute(
        self,
        query: str,
        principal: UserPrincipal,
        top_k: int = DEFAULT_TOP_K_FINAL,
        enable_graph: bool = True,
        enable_query_expansion: bool = False,
    ) -> CRAGExecutionResult:
        rewritten_history: list[str] = []
        initial_queries = (
            self._transformer.expand_multi_query(query) if enable_query_expansion else [query]
        )
        if len(initial_queries) > 1:
            rewritten_history.extend(initial_queries[1:])

        hybrid_hits = self._hybrid.retrieve(
            queries=initial_queries,
            principal=principal,
            top_k_final=top_k,
        )

        graph_hits: list[ScoredChunk] = []
        graph_entities: list[str] = []
        if enable_graph:
            graph_hits, graph_entities = self._graph.retrieve_graph_context(
                query=query,
                principal=principal,
                top_k=top_k,
            )

        best_score = hybrid_hits[0].score if hybrid_hits else 0.0
        status = CRAG_STATUS_CORRECT

        # Self-corrective query rewrite loop when initial retrieval confidence is weak
        attempt = 0
        while best_score < CRAG_RELEVANCE_PASS_THRESHOLD and attempt < CRAG_MAX_REWRITE_ATTEMPTS:
            attempt += 1
            rewritten_q = self._llm.generate(
                system_prompt="Rewrite queries to maximize technical keyword recall.",
                user_prompt=CRAG_REWRITE_PROMPT_TEMPLATE.format(question=query),
            ).strip()
            expanded = self._transformer.expand_multi_query(rewritten_q or query)
            for eq in expanded:
                if eq not in rewritten_history and eq != query:
                    rewritten_history.append(eq)

            retry_hits = self._hybrid.retrieve(
                queries=expanded,
                principal=principal,
                top_k_final=top_k,
            )
            if retry_hits and retry_hits[0].score > best_score:
                hybrid_hits = retry_hits
                best_score = retry_hits[0].score
                status = CRAG_STATUS_AMBIGUOUS_REWRITTEN

        # Combine Hybrid + Graph provenance if GraphRAG surfaced multi-hop context
        if graph_hits and hybrid_hits:
            # Preserve rerank scores on top hybrid hits while boosting multi-hop graph matches
            fused_pool = reciprocal_rank_fusion([hybrid_hits, graph_hits], top_k=top_k)
            score_map = {h.chunk.chunk_id: h.score for h in hybrid_hits}
            final_chunks = [
                ScoredChunk(
                    chunk=item.chunk,
                    score=max(score_map.get(item.chunk.chunk_id, 0.0), item.score),
                    channel="hybrid+graph" if item.chunk.chunk_id in score_map else "graph_ppr",
                    dense_score=item.dense_score,
                    sparse_score=item.sparse_score,
                )
                for item in fused_pool
            ]
        else:
            final_chunks = hybrid_hits or graph_hits

        top_final_score = max((c.score for c in final_chunks), default=0.0)
        if not final_chunks or top_final_score < CRAG_AMBIGUOUS_THRESHOLD:
            return CRAGExecutionResult(
                chunks=[],
                status=CRAG_STATUS_ABSTAINED,
                rewritten_queries=rewritten_history,
                graph_entities=graph_entities,
            )

        return CRAGExecutionResult(
            chunks=final_chunks[:top_k],
            status=status,
            rewritten_queries=rewritten_history,
            graph_entities=graph_entities,
        )
