"""Second-stage Precision Reranking (Cross-Interaction Scorer + MMR Diversification)."""

import numpy as np

from enterprise_rag.constants import MMR_LAMBDA_DEFAULT, STOPWORDS
from enterprise_rag.domain.models import ScoredChunk
from enterprise_rag.domain.protocols import Embedder
from enterprise_rag.indexing.bm25_index import tokenize_lexical


class CrossInteractionReranker:
    """Late/Cross-interaction reranker combining exact bigram/phrase alignment,
    IDF-like rare token coverage, and semantic embedding interaction.

    Models the role of a Cross-Encoder (e.g., `BAAI/bge-reranker-v2-m3` or Cohere Rerank)
    without requiring a multi-GB GPU download during local lab execution.
    """

    def __init__(self, embedder: Embedder) -> None:
        self._embedder = embedder

    def rerank(
        self,
        query: str,
        candidates: list[ScoredChunk],
        top_k: int,
    ) -> list[ScoredChunk]:
        if not candidates:
            return []

        q_tokens = tokenize_lexical(query)
        # Question words ("which", "what", "does") never appear in answers; counting them as
        # terms that must match would punish short, natural questions.
        q_set = {t for t in q_tokens if t not in STOPWORDS}
        q_bigrams = {
            (q_tokens[i], q_tokens[i + 1]) for i in range(len(q_tokens) - 1)
        }
        q_vec = self._embedder.embed_query(query)
        doc_vecs = self._embedder.embed_documents(
            [c.chunk.contextualized_content for c in candidates]
        )

        reranked: list[ScoredChunk] = []
        for idx, cand in enumerate(candidates):
            d_tokens = tokenize_lexical(cand.chunk.contextualized_content)
            d_set = set(d_tokens)
            d_bigrams = {
                (d_tokens[i], d_tokens[i + 1]) for i in range(len(d_tokens) - 1)
            }

            token_coverage = len(q_set & d_set) / max(1, len(q_set))
            bigram_bonus = (
                len(q_bigrams & d_bigrams) / max(1, len(q_bigrams)) if q_bigrams else 0.0
            )
            semantic_sim = float(np.dot(q_vec, doc_vecs[idx]))

            # Calibrated cross-interaction score
            cross_score = (
                0.45 * token_coverage
                + 0.20 * bigram_bonus
                + 0.25 * max(0.0, semantic_sim)
                + 0.10 * cand.score
            )
            reranked.append(
                ScoredChunk(
                    chunk=cand.chunk,
                    score=cross_score,
                    channel="reranked",
                    dense_score=cand.dense_score,
                    sparse_score=cand.sparse_score,
                    rerank_score=cross_score,
                )
            )

        reranked.sort(key=lambda item: item.score, reverse=True)
        return reranked[:top_k]


def maximal_marginal_relevance(
    query_vector: np.ndarray,
    candidates: list[ScoredChunk],
    embedder: Embedder,
    top_k: int,
    lambda_mult: float = MMR_LAMBDA_DEFAULT,
) -> list[ScoredChunk]:
    """Select diverse chunks maximizing relevance while penalizing near-duplicate redundancy."""
    if len(candidates) <= top_k:
        return candidates

    cand_vecs = embedder.embed_documents([c.chunk.content for c in candidates])
    rel_scores = np.array([c.score for c in candidates], dtype=np.float32)
    if rel_scores.max() > rel_scores.min():
        rel_scores = (rel_scores - rel_scores.min()) / (rel_scores.max() - rel_scores.min())

    selected_indices: list[int] = []
    remaining = list(range(len(candidates)))

    while remaining and len(selected_indices) < top_k:
        best_idx = remaining[0]
        best_mmr = -1e9
        for idx in remaining:
            relevance = float(rel_scores[idx])
            if not selected_indices:
                redundancy = 0.0
            else:
                sims = [float(np.dot(cand_vecs[idx], cand_vecs[s])) for s in selected_indices]
                redundancy = max(sims)
            mmr_val = lambda_mult * relevance - (1.0 - lambda_mult) * redundancy
            if mmr_val > best_mmr:
                best_mmr = mmr_val
                best_idx = idx

        selected_indices.append(best_idx)
        remaining.remove(best_idx)

    # Deduplicate parent chunks when using Parent-Child small-to-big retrieval
    deduped_results: list[ScoredChunk] = []
    seen_parents: set[str] = set()
    for i in selected_indices:
        item = candidates[i]
        pid = item.chunk.parent_chunk_id
        if pid and pid in seen_parents:
            continue
        if pid:
            seen_parents.add(pid)
        deduped_results.append(item)

    return deduped_results
