"""Freshness: stop serving superseded policies and prefer recent knowledge.

A RAG system that returns last year's policy next to this year's is *worse* than none,
because the answer sounds authoritative. Two mechanisms fix it:

* **Supersession** - a document declares `supersedes: <doc_id>`; the old one is removed from
  results, but ONLY when the reader is allowed to see the newer one (otherwise they would
  be left with nothing, or with an answer that silently hides that a newer policy exists).
* **Recency decay** - an exponential half-life gently favours newer documents when nothing
  explicitly supersedes anything.
"""

import dataclasses
from collections.abc import Iterable
from datetime import date

from enterprise_rag.constants import (
    FRESHNESS_HALF_LIFE_DAYS,
    FRESHNESS_RECENCY_WEIGHT,
    METADATA_EFFECTIVE_DATE,
    METADATA_SUPERSEDES,
)
from enterprise_rag.domain.models import Chunk, ScoredChunk


def _effective_date(chunk: Chunk) -> date | None:
    raw = chunk.metadata.get(METADATA_EFFECTIVE_DATE)
    try:
        return date.fromisoformat(str(raw)) if raw else None
    except ValueError:
        return None


class FreshnessPolicy:
    def __init__(
        self,
        superseded_doc_ids: set[str],
        half_life_days: float = FRESHNESS_HALF_LIFE_DAYS,
        recency_weight: float = FRESHNESS_RECENCY_WEIGHT,
    ) -> None:
        self._superseded = superseded_doc_ids
        self._half_life = half_life_days
        self._weight = recency_weight

    @classmethod
    def from_authorized_chunks(cls, authorized_chunks: Iterable[Chunk], **kwargs: float) -> "FreshnessPolicy":
        """Derive supersession from the chunks THIS reader may see (never from hidden ones)."""
        superseded = {
            str(chunk.metadata[METADATA_SUPERSEDES])
            for chunk in authorized_chunks
            if chunk.metadata.get(METADATA_SUPERSEDES)
        }
        return cls(superseded, **kwargs)

    def apply(self, results: list[ScoredChunk], today: date) -> list[ScoredChunk]:
        kept = [item for item in results if item.chunk.doc_id not in self._superseded]
        adjusted: list[ScoredChunk] = []
        for item in kept:
            effective = _effective_date(item.chunk)
            if effective is None:
                adjusted.append(item)
                continue
            age_days = max(0, (today - effective).days)
            decay = 0.5 ** (age_days / self._half_life)
            blended = item.score * ((1.0 - self._weight) + self._weight * decay)
            adjusted.append(dataclasses.replace(item, score=blended))
        adjusted.sort(key=lambda item: item.score, reverse=True)
        return adjusted
