"""Lab 07b as a service: browse the RAPTOR summary tree and search it under access control."""

from dataclasses import dataclass
from typing import TYPE_CHECKING

from enterprise_rag.constants import LAB_EXCERPT_CHARS
from enterprise_rag.domain.models import ScoredChunk, UserPrincipal
from enterprise_rag.security.rbac import RBACPolicyEngine

if TYPE_CHECKING:
    from enterprise_rag.lab.advanced.workbench import AdvancedWorkbench

LEAF_LEVEL = 0


@dataclass(frozen=True)
class TreeNodeView:
    node_id: str
    level: int
    classification: str
    source_doc_ids: list[str]
    child_ids: list[str]
    text: str


@dataclass(frozen=True)
class TreeView:
    level_counts: dict[int, int]
    nodes: list[TreeNodeView]
    visible_leaf_count: int
    hidden_node_count: int
    acl_violations: list[str]


@dataclass(frozen=True)
class TreeHit:
    rank: int
    chunk_id: str
    level: int
    doc_id: str
    section_path: str
    score: float
    excerpt: str


@dataclass(frozen=True)
class RaptorSearchResult:
    query: str
    leaf_hits: list[TreeHit]
    summary_hits: list[TreeHit]
    fused_hits: list[TreeHit]


class RaptorLab:
    def __init__(self, workbench: "AdvancedWorkbench") -> None:
        self._wb = workbench

    def tree(self, principal: UserPrincipal) -> TreeView:
        index = self._wb.raptor_index
        visible = [
            node
            for node in index.nodes.values()
            if RBACPolicyEngine.is_authorized(principal, node.chunk.acl)
        ]
        leaves = RBACPolicyEngine.filter_chunks(self._wb.chunks, principal)
        views = [
            TreeNodeView(
                node_id=node.chunk.chunk_id,
                level=node.level,
                classification=node.chunk.acl.classification,
                source_doc_ids=sorted(node.chunk.metadata.get("source_doc_ids", ())),
                child_ids=list(node.child_ids),
                text=node.chunk.content,
            )
            for node in sorted(visible, key=lambda n: (n.level, n.chunk.chunk_id))
        ]
        counts: dict[int, int] = {}
        for node in visible:
            counts[node.level] = counts.get(node.level, 0) + 1
        return TreeView(
            level_counts=dict(sorted(counts.items())),
            nodes=views,
            visible_leaf_count=len(leaves),
            hidden_node_count=len(index.nodes) - len(visible),
            acl_violations=index.acl_violations(self._wb.chunks),
        )

    def search(self, question: str, principal: UserPrincipal, top_k: int) -> RaptorSearchResult:
        index = self._wb.raptor_index
        leaf_results = self._wb.shared_runners["hybrid"](question, principal, top_k)
        summaries = index.search(question, principal, top_k)
        fused = index.search_with_leaves(question, principal, leaf_results, top_k)
        return RaptorSearchResult(
            query=question,
            leaf_hits=_hits(leaf_results, index),
            summary_hits=_hits(summaries, index),
            fused_hits=_hits(fused, index),
        )


def _hits(scored: list[ScoredChunk], index) -> list[TreeHit]:
    return [
        TreeHit(
            rank=position,
            chunk_id=item.chunk.chunk_id,
            level=index.nodes[item.chunk.chunk_id].level if item.chunk.chunk_id in index.nodes else LEAF_LEVEL,
            doc_id=item.chunk.doc_id,
            section_path=item.chunk.section_path,
            score=round(item.score, 4),
            excerpt=item.chunk.content[:LAB_EXCERPT_CHARS].replace("\n", " "),
        )
        for position, item in enumerate(scored, start=1)
    ]
