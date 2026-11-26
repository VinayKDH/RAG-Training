"""Enterprise GraphRAG: Entity-Relation Knowledge Graph + Pure-NumPy Personalized PageRank."""

import re

import networkx as nx
import numpy as np

from enterprise_rag.constants import (
    GRAPH_MAX_HOPS,
    GRAPH_PPR_ALPHA,
    GRAPH_PPR_MAX_ITER,
    GRAPH_PPR_TOLERANCE,
    GRAPH_TOP_ENTITIES_LIMIT,
)
from enterprise_rag.domain.models import Chunk, ScoredChunk, UserPrincipal
from enterprise_rag.security.rbac import RBACPolicyEngine

# Extracts backticked technical entities, PascalCase services, and ALLCAPS policy/error IDs
_ENTITY_PATTERN = re.compile(
    r"`([A-Za-z0-9_\-\.]+)`|\b([A-Z][a-z]+(?:[A-Z][a-z0-9]+)+)\b|\b([A-Z]{2,}(?:[-_][A-Z0-9]+)+)\b"
)
_RELATION_TRIGGERS: tuple[tuple[str, str], ...] = (
    ("depends on", "DEPENDS_ON"),
    ("owns", "OWNS"),
    ("owned by", "OWNED_BY"),
    ("escalates incidents to", "ESCALATES_TO"),
    ("escalations", "ESCALATES_TO"),
    ("emits settlement events to", "EMITS_TO"),
    ("consumes from", "CONSUMES_FROM"),
    ("page", "PAGES"),
)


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
    seed_set = set(seed_nodes)
    for s in seed_set:
        if s in node_idx:
            teleport[node_idx[s]] = 1.0
    if teleport.sum() == 0.0:
        return {}
    teleport /= teleport.sum()

    # Build row-stochastic transition matrix P (handling dangling nodes via teleport)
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
        safe_probs = np.divide(
            pi,
            row_sums,
            out=np.zeros_like(pi),
            where=row_sums > 0.0,
        )
        next_pi = (
            (1.0 - alpha) * teleport
            + alpha * (adj.T @ safe_probs + dangling_mass * teleport)
        )
        if float(np.abs(next_pi - pi).sum()) < tol:
            pi = next_pi
            break
        pi = next_pi

    return {nodes[i]: float(pi[i]) for i in range(n)}


class EnterpriseGraphRAG:
    """Property/Entity Knowledge Graph indexing co-occurrence and typed dependency edges,
    with RBAC-aware Personalized PageRank (PPR) multi-hop retrieval.
    """

    def __init__(self) -> None:
        self._graph = nx.Graph()
        self._entity_to_chunks: dict[str, list[Chunk]] = {}
        self._canonical_name: dict[str, str] = {}

    @property
    def graph(self) -> nx.Graph:
        return self._graph

    def index_chunks(self, chunks: list[Chunk]) -> None:
        for chunk in chunks:
            sentences = re.split(r"(?<=[.!?])\s+|\n+", chunk.content)
            chunk_entities = extract_entities(chunk.content)
            for ent in chunk_entities:
                key = ent.lower()
                self._canonical_name.setdefault(key, ent)
                self._graph.add_node(key, label=self._canonical_name[key])
                bucket = self._entity_to_chunks.setdefault(key, [])
                if all(existing.chunk_id != chunk.chunk_id for existing in bucket):
                    bucket.append(chunk)

            for sentence in sentences:
                sent_entities = [e.lower() for e in extract_entities(sentence)]
                if len(sent_entities) < 2:
                    continue
                lower_sent = sentence.lower()
                relation = "CO_OCCURS_WITH"
                for phrase, rel_label in _RELATION_TRIGGERS:
                    if phrase in lower_sent:
                        relation = rel_label
                        break
                for i in range(len(sent_entities)):
                    for j in range(i + 1, len(sent_entities)):
                        u, v = sent_entities[i], sent_entities[j]
                        if u != v:
                            prev_w = (
                                self._graph[u][v]["weight"] if self._graph.has_edge(u, v) else 0.0
                            )
                            self._graph.add_edge(u, v, relation=relation, weight=prev_w + 1.0)

    def retrieve_graph_context(
        self,
        query: str,
        principal: UserPrincipal,
        max_hops: int = GRAPH_MAX_HOPS,
        top_k: int = 4,
    ) -> tuple[list[ScoredChunk], list[str]]:
        if self._graph.number_of_nodes() == 0:
            return [], []

        lower_query = query.lower()
        seed_nodes = [node for node in self._graph.nodes if node in lower_query]
        if not seed_nodes:
            return [], []

        ppr_scores = compute_personalized_pagerank(
            self._graph,
            seed_nodes=seed_nodes,
            alpha=GRAPH_PPR_ALPHA,
        )

        # Restrict to <= max_hops ego neighborhood of seed entities
        reachable: set[str] = set()
        for seed in seed_nodes:
            ego = nx.ego_graph(self._graph, seed, radius=max_hops)
            reachable.update(ego.nodes)

        ranked_entities = sorted(
            (n for n in reachable if ppr_scores.get(n, 0.0) > 0.0),
            key=lambda n: ppr_scores[n],
            reverse=True,
        )[:GRAPH_TOP_ENTITIES_LIMIT]

        chunk_scores: dict[str, float] = {}
        chunk_lookup: dict[str, Chunk] = {}

        for ent in ranked_entities:
            ent_score = ppr_scores[ent]
            for chunk in self._entity_to_chunks.get(ent, []):
                if not RBACPolicyEngine.is_authorized(principal, chunk.acl):
                    continue
                chunk_lookup[chunk.chunk_id] = chunk
                chunk_scores[chunk.chunk_id] = chunk_scores.get(chunk.chunk_id, 0.0) + ent_score

        results = [
            ScoredChunk(
                chunk=chunk_lookup[cid],
                score=score,
                channel="graph_ppr",
            )
            for cid, score in chunk_scores.items()
        ]
        results.sort(key=lambda item: item.score, reverse=True)
        display_entities = [self._canonical_name.get(e, e) for e in ranked_entities]
        return results[:top_k], display_entities
