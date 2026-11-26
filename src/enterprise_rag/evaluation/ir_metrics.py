"""Classical Information Retrieval Metrics: Recall@K, Precision@K, MRR, and NDCG@K."""

import math


def recall_at_k(retrieved_doc_ids: list[str], expected_doc_ids: set[str], k: int) -> float:
    if not expected_doc_ids:
        return 1.0
    top_unique = set(retrieved_doc_ids[:k])
    return len(top_unique & expected_doc_ids) / len(expected_doc_ids)


def precision_at_k(retrieved_doc_ids: list[str], expected_doc_ids: set[str], k: int) -> float:
    sliced = retrieved_doc_ids[:k]
    if not sliced:
        return 0.0
    hits = sum(1 for doc_id in sliced if doc_id in expected_doc_ids)
    return hits / len(sliced)


def mean_reciprocal_rank(retrieved_doc_ids: list[str], expected_doc_ids: set[str]) -> float:
    for rank, doc_id in enumerate(retrieved_doc_ids, start=1):
        if doc_id in expected_doc_ids:
            return 1.0 / rank
    return 0.0


def ndcg_at_k(retrieved_doc_ids: list[str], expected_doc_ids: set[str], k: int) -> float:
    """Normalized Discounted Cumulative Gain with deduplicated document relevance."""
    if not expected_doc_ids or k <= 0:
        return 0.0

    dcg = 0.0
    seen: set[str] = set()
    for idx, doc_id in enumerate(retrieved_doc_ids[:k], start=1):
        if doc_id in expected_doc_ids and doc_id not in seen:
            seen.add(doc_id)
            dcg += 1.0 / math.log2(idx + 1.0)

    ideal_hits = min(len(expected_doc_ids), k)
    idcg = sum(1.0 / math.log2(idx + 1.0) for idx in range(1, ideal_hits + 1))
    return dcg / idcg if idcg > 0.0 else 0.0
