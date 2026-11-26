"""In-memory Numpy Vector Store with strict pre-retrieval RBAC metadata filtering."""

import numpy as np
from numpy.typing import NDArray

from enterprise_rag.domain.models import Chunk, ScoredChunk, UserPrincipal
from enterprise_rag.security.rbac import RBACPolicyEngine


class InMemoryVectorStore:
    """High-speed vectorized cosine store implementing mandatory pre-filtering."""

    def __init__(self) -> None:
        self._chunks_by_id: dict[str, Chunk] = {}
        self._vectors_by_id: dict[str, NDArray[np.float32]] = {}

    def upsert(self, chunks: list[Chunk], embeddings: NDArray[np.float32]) -> None:
        for idx, chunk in enumerate(chunks):
            self._chunks_by_id[chunk.chunk_id] = chunk
            self._vectors_by_id[chunk.chunk_id] = embeddings[idx]

    def search(
        self,
        query_vector: NDArray[np.float32],
        principal: UserPrincipal,
        top_k: int,
    ) -> list[ScoredChunk]:
        # Step 1: Pre-filter by tenant + RBAC policy BEFORE scoring
        authorized_ids = [
            cid
            for cid, chunk in self._chunks_by_id.items()
            if RBACPolicyEngine.is_authorized(principal, chunk.acl)
        ]
        if not authorized_ids:
            return []

        matrix = np.vstack([self._vectors_by_id[cid] for cid in authorized_ids])
        scores = matrix @ query_vector
        top_indices = np.argsort(-scores)[:top_k]

        return [
            ScoredChunk(
                chunk=self._chunks_by_id[authorized_ids[int(i)]],
                score=float(scores[int(i)]),
                channel="dense",
                dense_score=float(scores[int(i)]),
            )
            for i in top_indices
        ]

    def delete_document(self, doc_id: str) -> None:
        stale_ids = [cid for cid, chunk in self._chunks_by_id.items() if chunk.doc_id == doc_id]
        for cid in stale_ids:
            del self._chunks_by_id[cid]
            del self._vectors_by_id[cid]

    def get_vector(self, chunk_id: str) -> NDArray[np.float32] | None:
        return self._vectors_by_id.get(chunk_id)

    def all_authorized_chunks(self, principal: UserPrincipal) -> list[Chunk]:
        return RBACPolicyEngine.filter_chunks(list(self._chunks_by_id.values()), principal)

    def count(self) -> int:
        return len(self._chunks_by_id)
