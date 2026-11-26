"""Late interaction (ColBERT-style MaxSim) retrieval and reranking.

A bi-encoder squeezes a whole passage into ONE vector, which blurs rare details. Late
interaction keeps ONE VECTOR PER TOKEN and scores a query against a passage by letting every
query token pick its best-matching passage token ("MaxSim"), then averaging:

    score(q, d) = (1 / |q|) * sum_over_query_tokens( max_over_doc_tokens( q_i . d_j ) )

Precision improves on exact identifiers and multi-part questions; the price is storage
(a matrix per chunk instead of a vector). Access control is still applied BEFORE scoring.
"""

import numpy as np
from numpy.typing import NDArray

from enterprise_rag.constants import STOPWORDS
from enterprise_rag.domain.models import Chunk, ScoredChunk, UserPrincipal
from enterprise_rag.domain.protocols import Embedder
from enterprise_rag.retrieval.tokens import normalized_tokens
from enterprise_rag.security.rbac import RBACPolicyEngine

TokenMatrix = NDArray[np.float32]


class TokenEmbeddingCache:
    """Embeds each distinct token once; passages share the cache (corpora repeat vocabulary)."""

    def __init__(self, embedder: Embedder) -> None:
        self._embedder = embedder
        self._vectors: dict[str, NDArray[np.float32]] = {}

    def tokens(self, text: str) -> list[str]:
        return [t for t in normalized_tokens(text) if t not in STOPWORDS]

    def matrix(self, text: str) -> TokenMatrix:
        tokens = self.tokens(text)
        missing = [t for t in dict.fromkeys(tokens) if t not in self._vectors]
        if missing:
            for token, vector in zip(missing, self._embedder.embed_documents(missing), strict=True):
                self._vectors[token] = vector
        if not tokens:
            return np.zeros((0, self._embedder.dimension), dtype=np.float32)
        return np.vstack([self._vectors[t] for t in tokens]).astype(np.float32)


def max_sim(query_tokens: TokenMatrix, doc_tokens: TokenMatrix) -> float:
    """Mean over query tokens of the best cosine against any document token."""
    if query_tokens.shape[0] == 0 or doc_tokens.shape[0] == 0:
        return 0.0
    similarities = query_tokens @ doc_tokens.T
    return float(similarities.max(axis=1).mean())


class LateInteractionIndex:
    """Multi-vector index with mandatory RBAC pre-filtering (implements the retrieval port)."""

    def __init__(self, embedder: Embedder) -> None:
        self._cache = TokenEmbeddingCache(embedder)
        self._chunks: dict[str, Chunk] = {}
        self._matrices: dict[str, TokenMatrix] = {}
        self._tokens: dict[str, list[str]] = {}

    def upsert(self, chunks: list[Chunk]) -> None:
        for chunk in chunks:
            self._chunks[chunk.chunk_id] = chunk
            self._matrices[chunk.chunk_id] = self._cache.matrix(chunk.contextualized_content)
            self._tokens[chunk.chunk_id] = self._cache.tokens(chunk.contextualized_content)

    def delete_document(self, doc_id: str) -> None:
        for chunk_id in [c.chunk_id for c in self._chunks.values() if c.doc_id == doc_id]:
            del self._chunks[chunk_id]
            del self._matrices[chunk_id]
            del self._tokens[chunk_id]

    def stored_vectors(self) -> int:
        """Total token vectors held: the storage cost of late interaction."""
        return sum(matrix.shape[0] for matrix in self._matrices.values())

    def explain(self, query: str, chunk_id: str) -> list[tuple[str, str, float]]:
        """For each query token: the chunk token it matched best and the similarity.

        This is the interpretability bonus of late interaction: you can SEE why a chunk won.
        """
        query_tokens = self._cache.tokens(query)
        query_matrix = self._cache.matrix(query)
        doc_tokens = self._tokens[chunk_id]
        similarities = query_matrix @ self._matrices[chunk_id].T
        return [
            (token, doc_tokens[int(row.argmax())], round(float(row.max()), 3))
            for token, row in zip(query_tokens, similarities, strict=True)
        ]

    def search(self, query: str, principal: UserPrincipal, top_k: int) -> list[ScoredChunk]:
        query_matrix = self._cache.matrix(query)
        scored = [
            ScoredChunk(
                chunk=chunk,
                score=max_sim(query_matrix, self._matrices[chunk.chunk_id]),
                channel="late_interaction",
            )
            for chunk in self._chunks.values()
            if RBACPolicyEngine.is_authorized(principal, chunk.acl)
        ]
        scored.sort(key=lambda item: item.score, reverse=True)
        return scored[:top_k]


class LateInteractionReranker:
    """Second-stage MaxSim reranker; drop-in `Reranker` for `HybridRetriever`."""

    def __init__(self, embedder: Embedder) -> None:
        self._cache = TokenEmbeddingCache(embedder)

    def rerank(self, query: str, candidates: list[ScoredChunk], top_k: int) -> list[ScoredChunk]:
        query_matrix = self._cache.matrix(query)
        rescored: list[ScoredChunk] = []
        for item in candidates:
            score = max_sim(query_matrix, self._cache.matrix(item.chunk.contextualized_content))
            rescored.append(
                ScoredChunk(
                    chunk=item.chunk,
                    score=score,
                    channel="late_interaction",
                    dense_score=item.dense_score,
                    sparse_score=item.sparse_score,
                    rerank_score=score,
                )
            )
        rescored.sort(key=lambda item: item.score, reverse=True)
        return rescored[:top_k]
