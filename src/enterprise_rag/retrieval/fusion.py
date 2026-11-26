"""Rank-based and score-based Hybrid Fusion algorithms (RRF & Convex Linear Fusion)."""

from enterprise_rag.constants import (
    DEFAULT_DENSE_WEIGHT,
    DEFAULT_SPARSE_WEIGHT,
    RRF_K_CONSTANT,
)
from enterprise_rag.domain.models import Chunk, ScoredChunk


def reciprocal_rank_fusion(
    ranked_lists: list[list[ScoredChunk]],
    rrf_k: int = RRF_K_CONSTANT,
    top_k: int | None = None,
) -> list[ScoredChunk]:
    """Fuse arbitrary ranked lists without requiring score calibration across modalities.

    Formula: RRF(d) = sum_{r in rankings} 1 / (k + rank_r(d))
    """
    rrf_scores: dict[str, float] = {}
    chunk_map: dict[str, Chunk] = {}
    dense_map: dict[str, float] = {}
    sparse_map: dict[str, float] = {}

    for ranking in ranked_lists:
        for rank_idx, item in enumerate(ranking, start=1):
            cid = item.chunk.chunk_id
            chunk_map[cid] = item.chunk
            rrf_scores[cid] = rrf_scores.get(cid, 0.0) + (1.0 / (rrf_k + rank_idx))
            if item.dense_score != 0.0:
                dense_map[cid] = max(dense_map.get(cid, 0.0), item.dense_score)
            if item.sparse_score != 0.0:
                sparse_map[cid] = max(sparse_map.get(cid, 0.0), item.sparse_score)

    fused = [
        ScoredChunk(
            chunk=chunk_map[cid],
            score=score,
            channel="hybrid_rrf",
            dense_score=dense_map.get(cid, 0.0),
            sparse_score=sparse_map.get(cid, 0.0),
        )
        for cid, score in rrf_scores.items()
    ]
    fused.sort(key=lambda item: item.score, reverse=True)
    return fused[:top_k] if top_k is not None else fused


def convex_score_fusion(
    dense_results: list[ScoredChunk],
    sparse_results: list[ScoredChunk],
    dense_weight: float = DEFAULT_DENSE_WEIGHT,
    sparse_weight: float = DEFAULT_SPARSE_WEIGHT,
    top_k: int | None = None,
) -> list[ScoredChunk]:
    """Min-max normalize dense and sparse distributions before weighted convex combination."""

    def _minmax(items: list[ScoredChunk]) -> dict[str, float]:
        if not items:
            return {}
        vals = [x.score for x in items]
        lo, hi = min(vals), max(vals)
        span = (hi - lo) if hi > lo else 1.0
        return {x.chunk.chunk_id: (x.score - lo) / span if hi > lo else 1.0 for x in items}

    norm_d = _minmax(dense_results)
    norm_s = _minmax(sparse_results)
    chunks: dict[str, Chunk] = {}
    raw_d: dict[str, float] = {}
    raw_s: dict[str, float] = {}

    for item in dense_results:
        chunks[item.chunk.chunk_id] = item.chunk
        raw_d[item.chunk.chunk_id] = item.score
    for item in sparse_results:
        chunks[item.chunk.chunk_id] = item.chunk
        raw_s[item.chunk.chunk_id] = item.score

    combined = [
        ScoredChunk(
            chunk=chunks[cid],
            score=dense_weight * norm_d.get(cid, 0.0) + sparse_weight * norm_s.get(cid, 0.0),
            channel="hybrid_convex",
            dense_score=raw_d.get(cid, 0.0),
            sparse_score=raw_s.get(cid, 0.0),
        )
        for cid in chunks
    ]
    combined.sort(key=lambda item: item.score, reverse=True)
    return combined[:top_k] if top_k is not None else combined
