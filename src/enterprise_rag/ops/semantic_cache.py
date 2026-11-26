"""Tenant- & Role-Isolated Semantic Cache preventing cross-principal data leakage."""

import time
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from enterprise_rag.constants import (
    SEMANTIC_CACHE_MAX_ENTRIES,
    SEMANTIC_CACHE_SIMILARITY_THRESHOLD,
    SEMANTIC_CACHE_TTL_SECONDS,
)
from enterprise_rag.domain.models import Citation, RAGResponse, UserPrincipal


@dataclass
class _CacheEntry:
    query_vector: NDArray[np.float32]
    answer: str
    citations: list[Citation]
    created_at: float


class TenantIsolatedSemanticCache:
    """Vector-similarity cache partitioned by `(tenant_id, sorted_roles)`.

    Security invariant: Semantic similarity lookup ONLY scans the caller's exact
    `(tenant_id, role_set)` partition so cached confidential responses can never
    leak across unauthorized users asking semantically identical questions.
    """

    def __init__(
        self,
        similarity_threshold: float = SEMANTIC_CACHE_SIMILARITY_THRESHOLD,
        ttl_seconds: int = SEMANTIC_CACHE_TTL_SECONDS,
        max_entries_per_partition: int = SEMANTIC_CACHE_MAX_ENTRIES,
    ) -> None:
        self._threshold = similarity_threshold
        self._ttl = ttl_seconds
        self._max_entries = max_entries_per_partition
        self._partitions: dict[str, list[_CacheEntry]] = {}
        self._hits: int = 0
        self._misses: int = 0

    @staticmethod
    def _partition_key(principal: UserPrincipal) -> str:
        role_sig = ",".join(sorted(principal.roles))
        return f"{principal.tenant_id}::{role_sig}"

    def lookup(
        self,
        query_vector: NDArray[np.float32],
        principal: UserPrincipal,
    ) -> tuple[str, list[Citation]] | None:
        key = self._partition_key(principal)
        entries = self._partitions.get(key)
        if not entries:
            self._misses += 1
            return None

        now = time.monotonic()
        valid_entries = [e for e in entries if (now - e.created_at) <= self._ttl]
        self._partitions[key] = valid_entries
        if not valid_entries:
            self._misses += 1
            return None

        matrix = np.vstack([e.query_vector for e in valid_entries])
        sims = matrix @ query_vector
        best_idx = int(np.argmax(sims))
        if float(sims[best_idx]) >= self._threshold:
            self._hits += 1
            hit = valid_entries[best_idx]
            return hit.answer, list(hit.citations)

        self._misses += 1
        return None

    def store(
        self,
        query_vector: NDArray[np.float32],
        principal: UserPrincipal,
        response: RAGResponse,
    ) -> None:
        key = self._partition_key(principal)
        bucket = self._partitions.setdefault(key, [])
        if len(bucket) >= self._max_entries:
            bucket.pop(0)
        bucket.append(
            _CacheEntry(
                query_vector=query_vector,
                answer=response.answer,
                citations=list(response.citations),
                created_at=time.monotonic(),
            )
        )

    def invalidate(self) -> None:
        """Drop all cached answers (knowledge changed) while keeping hit/miss statistics."""
        self._partitions.clear()

    def clear(self) -> None:
        self._partitions.clear()
        self._hits = 0
        self._misses = 0

    @property
    def stats(self) -> dict[str, float | int]:
        total = self._hits + self._misses
        hit_rate = (self._hits / total) if total > 0 else 0.0
        return {
            "hits": self._hits,
            "misses": self._misses,
            "hit_rate": round(hit_rate, 4),
            "partitions": len(self._partitions),
        }
