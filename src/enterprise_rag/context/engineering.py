"""Fit the best evidence into a token budget and order it where models actually attend.

Two empirical facts drive this module:
* Context is not free. Cost and latency grow with prompt size and long prompts dilute focus.
* Position matters ("lost in the middle"): models use information at the start and end of a
  prompt more reliably than information buried in the middle.
"""

import dataclasses
import math
import re
from dataclasses import dataclass

import numpy as np

from enterprise_rag.constants import (
    CONTEXT_SENTENCE_LEXICAL_WEIGHT,
    CONTEXT_SENTENCE_SEMANTIC_WEIGHT,
    SENTENCE_SPLIT_PATTERN,
    TOKENS_PER_WORD,
)
from enterprise_rag.domain.models import Chunk, ScoredChunk
from enterprise_rag.domain.protocols import Embedder
from enterprise_rag.retrieval.tokens import content_tokens

_SENTENCE_SPLIT = re.compile(SENTENCE_SPLIT_PATTERN)


def estimate_tokens(text: str) -> int:
    """Cheap, provider-independent token estimate (words x ~1.3)."""
    return math.ceil(len(text.split()) * TOKENS_PER_WORD)


def reorder_for_attention[T](ranked: list[T]) -> list[T]:
    """Place the strongest items at the edges and the weakest in the middle.

    `ranked` must be best-first. Output positions fill 0, n-1, 1, n-2, ... so rank 1 is
    first, rank 2 is last, and the least relevant items end up in the middle of the prompt.
    """
    result: list[T | None] = [None] * len(ranked)
    left, right = 0, len(ranked) - 1
    for position, item in enumerate(ranked):
        if position % 2 == 0:
            result[left] = item
            left += 1
        else:
            result[right] = item
            right -= 1
    return [item for item in result if item is not None]


def truncate_to_budget(chunks: list[ScoredChunk], token_budget: int) -> list[ScoredChunk]:
    """Naive baseline: keep whole chunks, best first, until the budget is spent."""
    kept: list[ScoredChunk] = []
    used = 0
    for item in chunks:
        cost = estimate_tokens(item.chunk.generation_text)
        if used + cost > token_budget:
            continue
        kept.append(item)
        used += cost
    return kept


@dataclass(frozen=True)
class CompressionOutcome:
    chunks: list[ScoredChunk]
    tokens_before: int
    tokens_after: int
    sentences_kept: int
    sentences_total: int

    @property
    def savings_ratio(self) -> float:
        return 1.0 - self.tokens_after / max(1, self.tokens_before)


@dataclass(frozen=True)
class _Sentence:
    chunk_index: int
    position: int
    text: str
    score: float


class ExtractiveCompressor:
    """Keeps only the sentences most relevant to the question, across all chunks.

    Unlike truncation it never drops an entire useful chunk to save a few tokens; it drops
    the irrelevant *sentences* inside each chunk. Original order inside a chunk is preserved
    so the passage still reads naturally, and chunk ids (hence citations) are unchanged.
    """

    def __init__(self, embedder: Embedder) -> None:
        self._embedder = embedder

    def compress(
        self, query: str, chunks: list[ScoredChunk], token_budget: int
    ) -> CompressionOutcome:
        sentences = self._split(chunks)
        if not sentences:
            return CompressionOutcome(chunks, 0, 0, 0, 0)
        scored = self._score(query, sentences)
        tokens_before = sum(estimate_tokens(c.chunk.generation_text) for c in chunks)

        kept: list[_Sentence] = []
        used = 0
        for sentence in sorted(scored, key=lambda s: s.score, reverse=True):
            cost = estimate_tokens(sentence.text)
            if used + cost <= token_budget:
                kept.append(sentence)
                used += cost

        rebuilt: list[ScoredChunk] = []
        for index, item in enumerate(chunks):
            own = sorted((s for s in kept if s.chunk_index == index), key=lambda s: s.position)
            if not own:
                continue
            text = " ".join(s.text for s in own)
            compact: Chunk = dataclasses.replace(
                item.chunk,
                content=text,
                parent_content=None,
                metadata={**item.chunk.metadata, "compressed": True},
            )
            rebuilt.append(dataclasses.replace(item, chunk=compact))
        return CompressionOutcome(rebuilt, tokens_before, used, len(kept), len(scored))

    @staticmethod
    def _split(chunks: list[ScoredChunk]) -> list[_Sentence]:
        found: list[_Sentence] = []
        for chunk_index, item in enumerate(chunks):
            parts = [
                part.strip()
                for part in _SENTENCE_SPLIT.split(item.chunk.generation_text.replace("\n", " "))
                if part.strip()
            ]
            found.extend(_Sentence(chunk_index, pos, part, 0.0) for pos, part in enumerate(parts))
        return found

    def _score(self, query: str, sentences: list[_Sentence]) -> list[_Sentence]:
        query_vector = self._embedder.embed_query(query)
        vectors = self._embedder.embed_documents([s.text for s in sentences])
        semantic = vectors @ query_vector
        query_terms = content_tokens(query, 1)
        scored: list[_Sentence] = []
        for sentence, semantic_score in zip(sentences, semantic, strict=True):
            terms = content_tokens(sentence.text, 1)
            lexical = len(query_terms & terms) / max(1, len(query_terms))
            combined = (
                CONTEXT_SENTENCE_SEMANTIC_WEIGHT * float(np.clip(semantic_score, 0.0, 1.0))
                + CONTEXT_SENTENCE_LEXICAL_WEIGHT * lexical
            )
            scored.append(dataclasses.replace(sentence, score=combined))
        return scored
