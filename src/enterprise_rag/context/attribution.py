"""Post-hoc citation verification: does each cited source actually support each claim?

Inline citations make answers *look* trustworthy. This verifier checks that they *are*.
It flags three failure modes: unsupported claims, claims supported only by a different
chunk than the one cited (mis-citation), and claims with no citation at all.
"""

import re
from dataclasses import dataclass

from enterprise_rag.constants import (
    ATTRIBUTION_MIN_TOKEN_LENGTH,
    ATTRIBUTION_STATUS_MISCITED,
    ATTRIBUTION_STATUS_SUPPORTED,
    ATTRIBUTION_STATUS_UNCITED,
    ATTRIBUTION_STATUS_UNSUPPORTED,
    ATTRIBUTION_SUPPORT_THRESHOLD,
    CITATION_TAG_PATTERN,
    SENTENCE_SPLIT_PATTERN,
    TRAILING_CITATIONS_PATTERN,
)
from enterprise_rag.domain.models import ScoredChunk
from enterprise_rag.retrieval.tokens import content_tokens

_CITATION = re.compile(CITATION_TAG_PATTERN)
_SENTENCE_SPLIT = re.compile(SENTENCE_SPLIT_PATTERN)
_TRAILING_CITATIONS = re.compile(TRAILING_CITATIONS_PATTERN)


def split_cited_sentences(answer: str) -> list[str]:
    """Split into sentences, keeping each citation attached to the sentence it follows.

    Models write citations both before the full stop ("... days [c1].") and after it
    ("... days. [c1]"). Moving trailing tags in front of the stop makes both forms identical.
    """
    flat = answer.replace("\n", " ")
    flat = _TRAILING_CITATIONS.sub(lambda m: f" {m.group('tags')}{m.group('stop')}", flat)
    return [part for part in _SENTENCE_SPLIT.split(flat) if part.strip()]


@dataclass(frozen=True)
class SentenceAttribution:
    text: str
    cited_ids: tuple[str, ...]
    status: str
    support: float
    supporting_chunk_id: str | None


@dataclass(frozen=True)
class AttributionReport:
    sentences: list[SentenceAttribution]

    def _count(self, status: str) -> int:
        return sum(1 for s in self.sentences if s.status == status)

    @property
    def citation_precision(self) -> float:
        """Of the sentences that cite something, the share whose citation really supports them."""
        cited = [s for s in self.sentences if s.cited_ids]
        return self._count(ATTRIBUTION_STATUS_SUPPORTED) / len(cited) if cited else 1.0

    @property
    def citation_recall(self) -> float:
        """Of all claims, the share that are both cited and correctly supported."""
        return self._count(ATTRIBUTION_STATUS_SUPPORTED) / len(self.sentences) if self.sentences else 1.0

    @property
    def problems(self) -> list[SentenceAttribution]:
        return [s for s in self.sentences if s.status != ATTRIBUTION_STATUS_SUPPORTED]


class CitationVerifier:
    """Lexical-containment verifier (deterministic stand-in for an NLI / LLM judge)."""

    def __init__(self, threshold: float = ATTRIBUTION_SUPPORT_THRESHOLD) -> None:
        self._threshold = threshold

    @staticmethod
    def _content_tokens(text: str) -> set[str]:
        return content_tokens(text, ATTRIBUTION_MIN_TOKEN_LENGTH)

    def _support(self, claim_tokens: set[str], chunk: ScoredChunk) -> float:
        if not claim_tokens:
            return 0.0
        evidence = self._content_tokens(chunk.chunk.generation_text + " " + chunk.chunk.content)
        return len(claim_tokens & evidence) / len(claim_tokens)

    def verify(self, answer: str, chunks: list[ScoredChunk]) -> AttributionReport:
        by_id = {c.chunk.chunk_id: c for c in chunks}
        results: list[SentenceAttribution] = []
        for raw in split_cited_sentences(answer):
            cited = tuple(_CITATION.findall(raw))  # includes invented ids: they are failures too
            valid_cited = tuple(cid for cid in cited if cid in by_id)
            claim_tokens = self._content_tokens(_CITATION.sub("", raw))
            if not claim_tokens:
                continue
            scores = {c.chunk.chunk_id: self._support(claim_tokens, c) for c in chunks}
            best_id = max(scores, key=lambda cid: scores[cid], default=None)
            best = scores.get(best_id, 0.0) if best_id else 0.0
            cited_best = max((scores[cid] for cid in valid_cited), default=0.0)
            text = _CITATION.sub("", raw).strip()

            if valid_cited and cited_best >= self._threshold:
                status, support, source = (
                    ATTRIBUTION_STATUS_SUPPORTED,
                    cited_best,
                    max(valid_cited, key=lambda c: scores[c]),
                )
            elif best >= self._threshold:
                status = ATTRIBUTION_STATUS_MISCITED if cited else ATTRIBUTION_STATUS_UNCITED
                support, source = best, best_id
            else:
                status, support, source = ATTRIBUTION_STATUS_UNSUPPORTED, best, None
            results.append(SentenceAttribution(text, cited, status, round(support, 3), source))
        return AttributionReport(results)
