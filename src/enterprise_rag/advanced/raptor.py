"""RAPTOR: Recursive Abstractive Processing for Tree-Organised Retrieval.

Flat chunk retrieval answers *detail* questions ("what is the canary bake time?") but fails
*synthesis* questions ("what are the deployment safety principles?") because no single chunk
holds the answer. RAPTOR clusters chunks, summarises each cluster, then clusters and
summarises the summaries, building a tree. At query time ALL levels are searched together
("collapsed tree"), so broad questions match high-level summaries and narrow ones match leaves.

SECURITY INVARIANT: clustering happens *inside* one access-control partition. A summary
therefore inherits exactly the policy of the chunks it was built from and can never leak a
restricted fact to a reader who could not open the source chunks.
"""

import hashlib
import math
import re
from dataclasses import dataclass, field
from typing import Protocol

import numpy as np
from numpy.typing import NDArray

from enterprise_rag.constants import (
    RAPTOR_BRANCHING_FACTOR,
    RAPTOR_KMEANS_ITERATIONS,
    RAPTOR_MAX_LEVELS,
    RAPTOR_SUMMARY_PROMPT_TEMPLATE,
    RAPTOR_SUMMARY_SENTENCES,
    RAPTOR_SUMMARY_TITLE_TEMPLATE,
    SENTENCE_SPLIT_PATTERN,
)
from enterprise_rag.domain.models import AccessControlPolicy, Chunk, ScoredChunk, UserPrincipal
from enterprise_rag.domain.protocols import Embedder, LLMProvider
from enterprise_rag.retrieval.fusion import reciprocal_rank_fusion
from enterprise_rag.security.rbac import RBACPolicyEngine

_SENTENCE_SPLIT = re.compile(SENTENCE_SPLIT_PATTERN)
Matrix = NDArray[np.float32]


class Summarizer(Protocol):
    """Port: condense several passages into one short passage."""

    def summarize(self, passages: list[str]) -> str: ...


class ExtractiveSummarizer:
    """Offline summariser: keeps the sentences closest to the cluster's semantic centroid.

    Deterministic and API-free. It cannot paraphrase, so it is a teaching stand-in for an LLM.
    """

    def __init__(self, embedder: Embedder, max_sentences: int = RAPTOR_SUMMARY_SENTENCES) -> None:
        self._embedder = embedder
        self._max_sentences = max_sentences

    def summarize(self, passages: list[str]) -> str:
        sentences = [
            s.strip()
            for passage in passages
            for s in _SENTENCE_SPLIT.split(passage.replace("\n", " "))
            if len(s.strip()) > 0
        ]
        if len(sentences) <= self._max_sentences:
            return " ".join(sentences)
        vectors = self._embedder.embed_documents(sentences)
        centroid = vectors.mean(axis=0)
        ranked = np.argsort(-(vectors @ centroid), kind="stable")[: self._max_sentences]
        return " ".join(sentences[i] for i in sorted(int(r) for r in ranked))


class LLMSummarizer:
    """Abstractive summariser backed by any `LLMProvider` (use with a real model)."""

    def __init__(self, llm: LLMProvider) -> None:
        self._llm = llm

    def summarize(self, passages: list[str]) -> str:
        joined = "\n\n".join(passages)
        return self._llm.generate(
            "You write faithful, compact summaries.",
            RAPTOR_SUMMARY_PROMPT_TEMPLATE.format(passages=joined),
        ).strip()


def kmeans_labels(vectors: Matrix, k: int, iterations: int = RAPTOR_KMEANS_ITERATIONS) -> list[int]:
    """Deterministic k-means (farthest-point seeding, cosine geometry on unit vectors)."""
    count = vectors.shape[0]
    k = max(1, min(k, count))
    seeds = [0]
    while len(seeds) < k:
        best_similarity = (vectors @ vectors[seeds].T).max(axis=1)
        seeds.append(int(np.argmin(best_similarity)))
    centroids = vectors[seeds].copy()
    labels = np.zeros(count, dtype=int)
    for _ in range(iterations):
        labels = np.argmax(vectors @ centroids.T, axis=1)
        for cluster in range(k):
            members = vectors[labels == cluster]
            if len(members):
                mean = members.mean(axis=0)
                norm = np.linalg.norm(mean)
                centroids[cluster] = mean / (norm or 1.0)
    return [int(label) for label in labels]


@dataclass(frozen=True)
class RaptorNode:
    """One summary node; `chunk` is directly indexable and carries the inherited ACL."""

    chunk: Chunk
    level: int
    child_ids: tuple[str, ...]


@dataclass
class RaptorIndex:
    """Searchable collection of summary nodes (all levels in one flat pool)."""

    embedder: Embedder
    nodes: dict[str, RaptorNode] = field(default_factory=dict)
    vectors: dict[str, NDArray[np.float32]] = field(default_factory=dict)

    def add(self, node: RaptorNode) -> None:
        self.nodes[node.chunk.chunk_id] = node
        self.vectors[node.chunk.chunk_id] = self.embedder.embed_documents([node.chunk.content])[0]

    def levels(self) -> dict[int, int]:
        counts: dict[int, int] = {}
        for node in self.nodes.values():
            counts[node.level] = counts.get(node.level, 0) + 1
        return dict(sorted(counts.items()))

    def search(self, query: str, principal: UserPrincipal, top_k: int) -> list[ScoredChunk]:
        """Collapsed-tree search over authorised summary nodes only."""
        query_vector = self.embedder.embed_query(query)
        scored = [
            ScoredChunk(
                chunk=node.chunk,
                score=float(self.vectors[chunk_id] @ query_vector),
                channel=f"raptor_L{node.level}",
            )
            for chunk_id, node in self.nodes.items()
            if RBACPolicyEngine.is_authorized(principal, node.chunk.acl)
        ]
        scored.sort(key=lambda item: item.score, reverse=True)
        return scored[:top_k]

    def search_with_leaves(
        self, query: str, principal: UserPrincipal, leaf_results: list[ScoredChunk], top_k: int
    ) -> list[ScoredChunk]:
        """Collapsed tree: fuse leaf hits and summary hits so broad AND narrow questions work."""
        summary_hits = self.search(query, principal, top_k)
        pools = [pool for pool in (leaf_results, summary_hits) if pool]
        return reciprocal_rank_fusion(pools, top_k=top_k) if pools else []

    def invalidate_documents(self, doc_ids: set[str]) -> int:
        """Drop summaries built from changed documents (rebuild the tree afterwards)."""
        stale = [
            chunk_id
            for chunk_id, node in self.nodes.items()
            if doc_ids & set(node.chunk.metadata.get("source_doc_ids", ()))
        ]
        for chunk_id in stale:
            del self.nodes[chunk_id]
            del self.vectors[chunk_id]
        return len(stale)

    def acl_violations(self, leaf_chunks: list[Chunk]) -> list[str]:
        """Ids of summaries whose policy differs from any chunk they were built from."""
        leaf_acl = {chunk.chunk_id: chunk.acl for chunk in leaf_chunks}
        by_id = {node.chunk.chunk_id: node for node in self.nodes.values()}

        def sources(node: RaptorNode) -> list[AccessControlPolicy]:
            policies: list[AccessControlPolicy] = []
            for child_id in node.child_ids:
                if child_id in leaf_acl:
                    policies.append(leaf_acl[child_id])
                elif child_id in by_id:
                    policies.extend(sources(by_id[child_id]))
            return policies

        return [
            node.chunk.chunk_id
            for node in self.nodes.values()
            if any(policy != node.chunk.acl for policy in sources(node))
        ]


class RaptorTreeBuilder:
    """Builds a `RaptorIndex` from leaf chunks, one ACL partition at a time."""

    def __init__(
        self,
        embedder: Embedder,
        summarizer: Summarizer,
        branching_factor: int = RAPTOR_BRANCHING_FACTOR,
        max_levels: int = RAPTOR_MAX_LEVELS,
    ) -> None:
        self._embedder = embedder
        self._summarizer = summarizer
        self._branching = branching_factor
        self._max_levels = max_levels

    def build(self, leaf_chunks: list[Chunk]) -> RaptorIndex:
        index = RaptorIndex(embedder=self._embedder)
        partitions: dict[AccessControlPolicy, list[Chunk]] = {}
        for chunk in leaf_chunks:
            partitions.setdefault(chunk.acl, []).append(chunk)
        for policy, members in partitions.items():
            self._build_partition(index, policy, members)
        return index

    def _build_partition(
        self, index: RaptorIndex, policy: AccessControlPolicy, leaves: list[Chunk]
    ) -> None:
        partition_key = hashlib.blake2b(
            f"{policy.tenant_id}|{policy.classification}|{sorted(policy.allowed_roles)}".encode(),
            digest_size=4,
        ).hexdigest()
        level_chunks = list(leaves)
        for level in range(1, self._max_levels + 1):
            if len(level_chunks) < 2:
                return
            vectors = self._embedder.embed_documents([c.content for c in level_chunks])
            cluster_count = max(1, math.ceil(len(level_chunks) / self._branching))
            labels = kmeans_labels(vectors, cluster_count)
            next_level: list[Chunk] = []
            for cluster in sorted(set(labels)):
                members = [c for c, label in zip(level_chunks, labels, strict=True) if label == cluster]
                summary = self._summarizer.summarize([m.content for m in members])
                if not summary:
                    continue
                source_docs = sorted(
                    {
                        doc
                        for m in members
                        for doc in m.metadata.get("source_doc_ids", (m.doc_id,))
                    }
                )
                node_chunk = Chunk(
                    chunk_id=f"raptor_L{level}_{partition_key}_{cluster}",
                    doc_id=source_docs[0] if len(source_docs) == 1 else f"raptor_{partition_key}",
                    title=RAPTOR_SUMMARY_TITLE_TEMPLATE.format(level=level),
                    content=summary,
                    contextualized_content=summary,
                    section_path=f"RAPTOR/L{level}",
                    acl=policy,
                    metadata={"level": level, "source_doc_ids": source_docs},
                )
                index.add(RaptorNode(node_chunk, level, tuple(m.chunk_id for m in members)))
                next_level.append(node_chunk)
            if len(next_level) >= len(level_chunks):
                return  # no compression happened; stop rather than loop
            level_chunks = next_level
