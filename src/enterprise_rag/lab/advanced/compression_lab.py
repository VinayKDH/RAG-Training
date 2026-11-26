"""Lab 07 as a service: vector compression trade-offs and late-interaction retrieval."""

import re
from dataclasses import dataclass
from functools import cached_property
from typing import TYPE_CHECKING

import numpy as np

from enterprise_rag.constants import (
    ADV_COMPRESSION_QUERY_COUNT,
    ADV_COMPRESSION_TOP_K,
    ADV_MIN_SENTENCE_WORDS,
    ADV_NOISY_QUERY_STRIDE,
    ADV_OVERSAMPLE_FACTORS,
    ADV_SENTENCE_SPLIT_PATTERN,
    COMPRESSION_MATRYOSHKA_DIMENSIONS,
)
from enterprise_rag.domain.models import UserPrincipal
from enterprise_rag.indexing.compression import (
    CompressionResult,
    PrefixRotation,
    binary_search_with_rescore,
    evaluate_compression,
    quantize_binary,
    top_k_indices,
)
from enterprise_rag.ingestion import load_handbook_corpus
from enterprise_rag.lab.retrieval_compare import RankedHit, to_ranked_hits

if TYPE_CHECKING:
    from enterprise_rag.lab.advanced.workbench import AdvancedWorkbench

_SENTENCE_SPLIT = re.compile(ADV_SENTENCE_SPLIT_PATTERN)


@dataclass(frozen=True)
class OversamplePoint:
    oversample: int
    candidates: int
    recall_at_k: float


@dataclass(frozen=True)
class CompressionReport:
    vector_count: int
    query_count: int
    dimension: int
    k: int
    schemes: list[CompressionResult]
    oversample_curve: list[OversamplePoint]


@dataclass(frozen=True)
class TokenMatch:
    query_token: str
    document_token: str
    similarity: float


@dataclass(frozen=True)
class LateInteractionResult:
    query: str
    dense_hits: list[RankedHit]
    late_hits: list[RankedHit]
    explained_chunk_id: str | None
    matches: list[TokenMatch]
    stored_vectors: int
    chunk_count: int


class CompressionLab:
    def __init__(self, workbench: "AdvancedWorkbench") -> None:
        self._wb = workbench

    @cached_property
    def _sentences(self) -> list[str]:
        return [
            sentence.strip()
            for document in load_handbook_corpus()
            for sentence in _SENTENCE_SPLIT.split(document.content)
            if len(sentence.split()) >= ADV_MIN_SENTENCE_WORDS
        ]

    @cached_property
    def report(self) -> CompressionReport:
        embedder = self._wb.engine.embedder
        sentences = self._sentences
        vectors = embedder.embed_documents(sentences)
        step = max(1, len(sentences) // ADV_COMPRESSION_QUERY_COUNT)
        noisy = [
            " ".join(sentence.split()[::ADV_NOISY_QUERY_STRIDE])
            for sentence in sentences[::step][:ADV_COMPRESSION_QUERY_COUNT]
        ]
        queries = embedder.embed_documents(noisy)
        k = ADV_COMPRESSION_TOP_K
        schemes = evaluate_compression(
            vectors, queries, k, COMPRESSION_MATRYOSHKA_DIMENSIONS, PrefixRotation.fit(vectors)
        )
        bits = quantize_binary(vectors)
        exact = [top_k_indices(vectors @ q, k) for q in queries]
        curve = []
        for factor in ADV_OVERSAMPLE_FACTORS:
            found = [binary_search_with_rescore(q, vectors, bits, k, factor) for q in queries]
            recall = float(np.mean([len(set(e) & set(f)) / k for e, f in zip(exact, found, strict=True)]))
            curve.append(OversamplePoint(factor, k * factor, round(recall, 4)))
        return CompressionReport(
            vector_count=len(sentences),
            query_count=len(noisy),
            dimension=int(vectors.shape[1]),
            k=k,
            schemes=schemes,
            oversample_curve=curve,
        )

    def late_search(self, question: str, principal: UserPrincipal, top_k: int) -> LateInteractionResult:
        engine = self._wb.engine
        index = self._wb.late_index
        dense = engine.vector_store.search(engine.embedder.embed_query(question), principal, top_k)
        late = index.search(question, principal, top_k)
        top_id = late[0].chunk.chunk_id if late else None
        matches = (
            [TokenMatch(q, d, round(sim, 4)) for q, d, sim in index.explain(question, top_id)]
            if top_id
            else []
        )
        return LateInteractionResult(
            query=question,
            dense_hits=to_ranked_hits(dense),
            late_hits=to_ranked_hits(late),
            explained_chunk_id=top_id,
            matches=matches,
            stored_vectors=index.stored_vectors(),
            chunk_count=len(self._wb.chunks),
        )
