"""Architectural Ports (Protocols) decoupling domain logic from infrastructure."""

from collections.abc import Callable, Iterator
from typing import Protocol, runtime_checkable

import numpy as np
from numpy.typing import NDArray

from enterprise_rag.domain.models import Chunk, Document, ScoredChunk, UserPrincipal


@runtime_checkable
class Embedder(Protocol):
    """Port for converting text strings into dense float32 vectors."""

    @property
    def dimension(self) -> int:
        """Vector dimensionality."""
        ...

    def embed_documents(self, texts: list[str]) -> NDArray[np.float32]:
        """Embed a batch of documents into shape (N, D) L2-normalized vectors."""
        ...

    def embed_query(self, text: str) -> NDArray[np.float32]:
        """Embed a single query into shape (D,) L2-normalized vector."""
        ...


@runtime_checkable
class LLMProvider(Protocol):
    """Port for chat/instruct LLM generation and token streaming."""

    @property
    def model_name(self) -> str:
        """Identifier of underlying model."""
        ...

    def generate(self, system_prompt: str, user_prompt: str) -> str:
        """Synchronous completion."""
        ...

    def stream_generate(self, system_prompt: str, user_prompt: str) -> Iterator[str]:
        """Yield incremental response chunks for SSE streaming."""
        ...


@runtime_checkable
class ChunkingStrategy(Protocol):
    """Strategy interface for splitting enterprise documents into Chunks."""

    def chunk_document(self, document: Document) -> list[Chunk]:
        """Partition a document into retrieval chunks preserving ACL metadata."""
        ...


@runtime_checkable
class VectorRepository(Protocol):
    """Repository port for dense ANN storage with mandatory RBAC pre-filtering."""

    def upsert(self, chunks: list[Chunk], embeddings: NDArray[np.float32]) -> None:
        """Insert or update chunks and dense vectors."""
        ...

    def search(
        self,
        query_vector: NDArray[np.float32],
        principal: UserPrincipal,
        top_k: int,
    ) -> list[ScoredChunk]:
        """Return top-K authorized chunks scored by cosine similarity."""
        ...

    def delete_document(self, doc_id: str) -> None:
        """Remove every chunk belonging to `doc_id` (no-op when unknown)."""
        ...

    def count(self) -> int:
        """Total indexed chunks across tenants."""
        ...


@runtime_checkable
class Reranker(Protocol):
    """Strategy port for second-stage precision reranking."""

    def rerank(
        self,
        query: str,
        candidates: list[ScoredChunk],
        top_k: int,
    ) -> list[ScoredChunk]:
        """Re-score and sort candidate chunks for precision@K."""
        ...


StrategyRunner = Callable[[str, UserPrincipal, int], list[ScoredChunk]]
"""A retrieval strategy as a plain function: (query, principal, top_k) -> ranked chunks."""
