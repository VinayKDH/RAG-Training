"""Lab 08 as a service: fit evidence into a token budget, then verify the citations."""

from dataclasses import dataclass
from typing import TYPE_CHECKING

from enterprise_rag.constants import ADV_CONTEXT_RETRIEVE_TOP_K
from enterprise_rag.context import (
    CitationVerifier,
    ExtractiveCompressor,
    estimate_tokens,
    reorder_for_attention,
    truncate_to_budget,
)
from enterprise_rag.domain.models import ScoredChunk, UserPrincipal

if TYPE_CHECKING:
    from enterprise_rag.lab.advanced.workbench import AdvancedWorkbench


@dataclass(frozen=True)
class ContextChunk:
    chunk_id: str
    doc_id: str
    section_path: str
    tokens: int
    text: str


@dataclass(frozen=True)
class BudgetOutcome:
    strategy: str
    tokens_used: int
    chunks: list[ContextChunk]


@dataclass(frozen=True)
class CitationLine:
    text: str
    status: str
    cited_ids: list[str]
    supporting_chunk_id: str | None
    support: float


@dataclass(frozen=True)
class ContextResult:
    question: str
    token_budget: int
    guardrail_flags: list[str]
    retrieved: list[ContextChunk]
    retrieved_tokens: int
    truncation: BudgetOutcome
    compression: BudgetOutcome
    sentences_kept: int
    sentences_total: int
    attention_order: list[str]
    answer: str
    citation_lines: list[CitationLine]
    citation_precision: float
    citation_recall: float


def _view(item: ScoredChunk, *, full_text: bool = False) -> ContextChunk:
    text = item.chunk.generation_text if full_text else item.chunk.content
    return ContextChunk(
        chunk_id=item.chunk.chunk_id,
        doc_id=item.chunk.doc_id,
        section_path=item.chunk.section_path,
        tokens=estimate_tokens(text),
        text=text,
    )


def _outcome(strategy: str, chunks: list[ScoredChunk]) -> BudgetOutcome:
    views = [_view(item) for item in chunks]
    return BudgetOutcome(strategy, sum(v.tokens for v in views), views)


class ContextLab:
    def __init__(self, workbench: "AdvancedWorkbench") -> None:
        self._wb = workbench

    def run(self, question: str, principal: UserPrincipal, token_budget: int) -> ContextResult:
        engine = self._wb.engine
        response = engine.query(question, principal=principal, use_cache=False)
        retrieved = response.retrieved_chunks[:ADV_CONTEXT_RETRIEVE_TOP_K]
        truncated = truncate_to_budget(retrieved, token_budget)
        compressed = ExtractiveCompressor(engine.embedder).compress(question, retrieved, token_budget)
        report = CitationVerifier().verify(response.answer, retrieved)
        lines = [
            CitationLine(
                text=item.text,
                status=item.status,
                cited_ids=list(item.cited_ids),
                supporting_chunk_id=item.supporting_chunk_id,
                support=round(item.support, 3),
            )
            for item in report.sentences
        ]
        retrieved_views = [_view(item, full_text=True) for item in retrieved]
        return ContextResult(
            question=question,
            token_budget=token_budget,
            guardrail_flags=response.guardrail_flags,
            retrieved=retrieved_views,
            retrieved_tokens=sum(v.tokens for v in retrieved_views),
            truncation=_outcome("truncate", truncated),
            compression=_outcome("compress", compressed.chunks),
            sentences_kept=compressed.sentences_kept,
            sentences_total=compressed.sentences_total,
            attention_order=[item.chunk.chunk_id for item in reorder_for_attention(retrieved)],
            answer=response.answer,
            citation_lines=lines,
            citation_precision=round(report.citation_precision, 3),
            citation_recall=round(report.citation_recall, 3),
        )
