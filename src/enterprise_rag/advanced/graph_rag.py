"""Enterprise GraphRAG: access-controlled entity graph + pure-NumPy Personalized PageRank.

Security invariant: every graph query runs on the *authorized subgraph* of the caller. A node
or edge is visible only if at least one chunk that supports it is readable by the caller, so
entity names from restricted documents can never leak through graph traversal.
"""

import re
from dataclasses import dataclass

import networkx as nx
import numpy as np

from enterprise_rag.constants import (
    GRAPH_MAX_HOPS,
    GRAPH_PPR_ALPHA,
    GRAPH_PPR_MAX_ITER,
    GRAPH_PPR_TOLERANCE,
    GRAPH_RELATION_DEFAULT,
    GRAPH_RELATION_TRIGGERS,
    GRAPH_TOP_ENTITIES_LIMIT,
)
from enterprise_rag.domain.models import Chunk, ScoredChunk, UserPrincipal
from enterprise_rag.security.rbac import RBACPolicyEngine

# Extracts backticked technical entities, PascalCase services, and ALLCAPS policy/error IDs
_ENTITY_PATTERN = re.compile(
    r"`([A-Za-z0-9_\-\.]+)`|\b([A-Z][a-z]+(?:[A-Z][a-z0-9]+)+)\b|\b([A-Z]{2,}(?:[-_][A-Z0-9]+)+)\b"
)
_SENTENCE_SPLIT = re.compile(r"(?<=[.!?])\s+|\n+")
_ENTITY_BOUNDARY_TEMPLATE = r"(?<![a-z0-9_\-]){entity}(?![a-z0-9_\-])"


def extract_entities(text: str) -> list[str]:
    found: list[str] = []
    seen: set[str] = set()
    for match in _ENTITY_PATTERN.finditer(text):
        entity = next((g for g in match.groups() if g), "")
        if len(entity) < 3 or entity.startswith("--"):
            continue
        norm = entity.strip()
        if norm.lower() not in seen:
            seen.add(norm.lower())
            found.append(norm)
    return found


def compute_personalized_pagerank(
    graph: nx.Graph,
    seed_nodes: list[str],
    alpha: float = GRAPH_PPR_ALPHA,
    max_iter: int = GRAPH_PPR_MAX_ITER,
    tol: float = GRAPH_PPR_TOLERANCE,
) -> dict[str, float]:
    """Pure-NumPy power-iteration Personalized PageRank solver:
    pi^{(t+1)} = (1 - alpha) * v_S + alpha * P^T * pi^{(t)}
    """
    nodes = list(graph.nodes)
    n = len(nodes)
    if n == 0 or not seed_nodes:
        return {}

    node_idx = {node: idx for idx, node in enumerate(nodes)}
    teleport = np.zeros(n, dtype=np.float64)
    for s in set(seed_nodes):
        if s in node_idx:
            teleport[node_idx[s]] = 1.0
    if teleport.sum() == 0.0:
        return {}
    teleport /= teleport.sum()

    # Build symmetric weighted adjacency; dangling mass is redistributed via teleport
    adj = np.zeros((n, n), dtype=np.float64)
    for u, v, data in graph.edges(data=True):
        w = float(data.get("weight", 1.0))
        i, j = node_idx[u], node_idx[v]
        adj[i, j] += w
        adj[j, i] += w

    row_sums = adj.sum(axis=1)
    pi = teleport.copy()

    for _ in range(max_iter):
        dangling_mass = float(pi[row_sums == 0.0].sum())
        safe_probs = np.divide(pi, row_sums, out=np.zeros_like(pi), where=row_sums > 0.0)
        next_pi = (1.0 - alpha) * teleport + alpha * (adj.T @ safe_probs + dangling_mass * teleport)
        if float(np.abs(next_pi - pi).sum()) < tol:
            pi = next_pi
            break
        pi = next_pi

    return {nodes[i]: float(pi[i]) for i in range(n)}


@dataclass(frozen=True)
class _EdgeEvidence:
    """How often (and with which relation) one chunk supports one graph edge."""

    count: int
    relation: str


@dataclass(frozen=True)
class GraphNodeView:
    entity_id: str
    label: str
    score: float
    is_seed: bool
    degree: int


@dataclass(frozen=True)
class GraphEdgeView:
    source: str
    target: str
    relation: str
    weight: float


@dataclass(frozen=True)
class GraphView:
    nodes: list[GraphNodeView]
    edges: list[GraphEdgeView]
    seeds: list[str]


class EnterpriseGraphRAG:
    """Entity knowledge graph with chunk-level provenance and RBAC-aware PPR retrieval."""

    def __init__(self) -> None:
        self._graph = nx.Graph()
        self._chunks: dict[str, Chunk] = {}
        self._entity_chunk_ids: dict[str, set[str]] = {}
        self._canonical_name: dict[str, str] = {}

    @property
    def graph(self) -> nx.Graph:
        """The full, unfiltered graph. For diagnostics only; never expose it to callers."""
        return self._graph

    # ------------------------------------------------------------------ indexing

    def index_chunks(self, chunks: list[Chunk]) -> None:
        for chunk in chunks:
            self._chunks[chunk.chunk_id] = chunk
            for ent in extract_entities(chunk.content):
                key = ent.lower()
                self._canonical_name.setdefault(key, ent)
                self._graph.add_node(key)
                self._entity_chunk_ids.setdefault(key, set()).add(chunk.chunk_id)

            for sentence in _SENTENCE_SPLIT.split(chunk.content):
                self._index_sentence(sentence, chunk.chunk_id)

    def _index_sentence(self, sentence: str, chunk_id: str) -> None:
        entities = [e.lower() for e in extract_entities(sentence)]
        if len(entities) < 2:
            return
        lowered = sentence.lower()
        relation = GRAPH_RELATION_DEFAULT
        for phrase, label in GRAPH_RELATION_TRIGGERS:
            if phrase in lowered:
                relation = label
                break
        for i, u in enumerate(entities):
            for v in entities[i + 1 :]:
                if u == v:
                    continue
                if not self._graph.has_edge(u, v):
                    self._graph.add_edge(u, v, evidence={})
                evidence: dict[str, _EdgeEvidence] = self._graph[u][v]["evidence"]
                previous = evidence.get(chunk_id)
                evidence[chunk_id] = _EdgeEvidence(
                    count=(previous.count if previous else 0) + 1, relation=relation
                )

    def remove_document(self, doc_id: str) -> None:
        """Forget everything contributed by `doc_id` (used when a document is re-ingested)."""
        stale_ids = {cid for cid, chunk in self._chunks.items() if chunk.doc_id == doc_id}
        if not stale_ids:
            return
        for cid in stale_ids:
            del self._chunks[cid]

        for entity in list(self._entity_chunk_ids):
            self._entity_chunk_ids[entity] -= stale_ids
            if not self._entity_chunk_ids[entity]:
                del self._entity_chunk_ids[entity]
                self._canonical_name.pop(entity, None)
                if self._graph.has_node(entity):
                    self._graph.remove_node(entity)

        for u, v, data in list(self._graph.edges(data=True)):
            evidence: dict[str, _EdgeEvidence] = data["evidence"]
            for cid in stale_ids & evidence.keys():
                del evidence[cid]
            if not evidence:
                self._graph.remove_edge(u, v)

    # ------------------------------------------------------------ authorization

    def authorized_subgraph(self, principal: UserPrincipal) -> nx.Graph:
        """Weighted graph containing only entities/edges backed by chunks the caller may read."""
        readable = {
            cid
            for cid, chunk in self._chunks.items()
            if RBACPolicyEngine.is_authorized(principal, chunk.acl)
        }
        visible = nx.Graph()
        for entity, chunk_ids in self._entity_chunk_ids.items():
            if chunk_ids & readable:
                visible.add_node(entity, label=self._canonical_name.get(entity, entity))

        for u, v, data in self._graph.edges(data=True):
            if u not in visible or v not in visible:
                continue
            support = [ev for cid, ev in data["evidence"].items() if cid in readable]
            if not support:
                continue
            specific = next((e.relation for e in support if e.relation != GRAPH_RELATION_DEFAULT), None)
            visible.add_edge(
                u,
                v,
                weight=float(sum(e.count for e in support)),
                relation=specific or GRAPH_RELATION_DEFAULT,
            )
        return visible

    @staticmethod
    def _find_seeds(graph: nx.Graph, query: str) -> list[str]:
        lowered = query.lower()
        return [
            node
            for node in graph.nodes
            if re.search(_ENTITY_BOUNDARY_TEMPLATE.format(entity=re.escape(node)), lowered)
        ]

    # ----------------------------------------------------------------- retrieval

    def retrieve_graph_context(
        self,
        query: str,
        principal: UserPrincipal,
        max_hops: int = GRAPH_MAX_HOPS,
        top_k: int = 4,
    ) -> tuple[list[ScoredChunk], list[str]]:
        visible = self.authorized_subgraph(principal)
        seed_nodes = self._find_seeds(visible, query)
        if not seed_nodes:
            return [], []

        ppr_scores = compute_personalized_pagerank(visible, seed_nodes=seed_nodes)

        reachable: set[str] = set()
        for seed in seed_nodes:
            reachable.update(nx.ego_graph(visible, seed, radius=max_hops).nodes)

        ranked_entities = sorted(
            (n for n in reachable if ppr_scores.get(n, 0.0) > 0.0),
            key=lambda n: ppr_scores[n],
            reverse=True,
        )[:GRAPH_TOP_ENTITIES_LIMIT]

        chunk_scores: dict[str, float] = {}
        for entity in ranked_entities:
            for cid in self._entity_chunk_ids.get(entity, ()):
                chunk = self._chunks[cid]
                if RBACPolicyEngine.is_authorized(principal, chunk.acl):
                    chunk_scores[cid] = chunk_scores.get(cid, 0.0) + ppr_scores[entity]

        results = sorted(
            (
                ScoredChunk(chunk=self._chunks[cid], score=score, channel="graph_ppr")
                for cid, score in chunk_scores.items()
            ),
            key=lambda item: item.score,
            reverse=True,
        )
        labels = [visible.nodes[e]["label"] for e in ranked_entities]
        return results[:top_k], labels

    # ---------------------------------------------------------------- visual API

    def export_view(self, principal: UserPrincipal, query: str | None = None) -> GraphView:
        """Authorized graph for visualization; node scores are PPR values when a query is given."""
        visible = self.authorized_subgraph(principal)
        seeds = self._find_seeds(visible, query) if query else []
        scores = compute_personalized_pagerank(visible, seeds) if seeds else {}
        top_score = max(scores.values(), default=0.0)

        nodes = [
            GraphNodeView(
                entity_id=node,
                label=visible.nodes[node]["label"],
                score=round(scores.get(node, 0.0) / top_score, 4) if top_score > 0.0 else 0.0,
                is_seed=node in seeds,
                degree=int(visible.degree(node)),
            )
            for node in visible.nodes
        ]
        edges = [
            GraphEdgeView(source=u, target=v, relation=d["relation"], weight=d["weight"])
            for u, v, d in visible.edges(data=True)
        ]
        return GraphView(nodes=nodes, edges=edges, seeds=seeds)
