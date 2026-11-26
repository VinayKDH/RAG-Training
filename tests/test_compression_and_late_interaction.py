"""Vector compression trade-offs and ColBERT-style late interaction retrieval."""

import numpy as np
import pytest

from enterprise_rag.constants import COMPRESSION_MATRYOSHKA_DIMENSIONS
from enterprise_rag.indexing.compression import (
    PrefixRotation,
    binary_search_with_rescore,
    dequantize_int8,
    evaluate_compression,
    hamming_similarity,
    quantize_binary,
    quantize_int8,
    top_k_indices,
    truncate_and_renormalize,
)
from enterprise_rag.retrieval.late_interaction import (
    LateInteractionIndex,
    LateInteractionReranker,
    max_sim,
)


def _queries(embedder, sentences: list[str], count: int = 40) -> np.ndarray:
    """Noisy queries: every second word of a sentence (a different, shorter phrasing)."""
    step = max(1, len(sentences) // count)
    return embedder.embed_documents([" ".join(s.split()[::2]) for s in sentences[::step][:count]])


class TestPrimitives:
    def test_truncation_keeps_unit_norm_and_rejects_bad_dimensions(self, handbook_sentence_vectors):
        _, vectors = handbook_sentence_vectors
        small = truncate_and_renormalize(vectors, 64)
        assert small.shape == (vectors.shape[0], 64)
        assert np.allclose(np.linalg.norm(small, axis=1), 1.0, atol=1e-5)
        for bad in (0, vectors.shape[1] + 1):
            with pytest.raises(ValueError):
                truncate_and_renormalize(vectors, bad)

    def test_int8_round_trip_is_close(self, handbook_sentence_vectors):
        _, vectors = handbook_sentence_vectors
        codes, scale = quantize_int8(vectors)
        assert codes.dtype == np.int8
        assert np.abs(dequantize_int8(codes, scale) - vectors).max() < scale

    def test_binary_is_32x_smaller_and_self_similarity_is_one(self, handbook_sentence_vectors):
        _, vectors = handbook_sentence_vectors
        bits = quantize_binary(vectors)
        assert bits.nbytes * 32 == vectors.nbytes
        assert hamming_similarity(bits[0], bits)[0] == pytest.approx(1.0)

    def test_rescoring_recovers_recall_as_oversampling_grows(
        self, handbook_engine, handbook_sentence_vectors
    ):
        sentences, vectors = handbook_sentence_vectors
        queries = _queries(handbook_engine.embedder, sentences)
        bits = quantize_binary(vectors)
        exact = [top_k_indices(vectors @ q, 5) for q in queries]

        def recall(oversample: int) -> float:
            found = [binary_search_with_rescore(q, vectors, bits, 5, oversample) for q in queries]
            return float(np.mean([len(set(e) & set(f)) / 5 for e, f in zip(exact, found, strict=True)]))

        assert recall(16) > recall(2)
        assert recall(len(vectors)) == pytest.approx(1.0)  # scanning everything is exact


class TestEvaluateCompression:
    def test_reference_is_exact_and_memory_ratios_are_correct(
        self, handbook_engine, handbook_sentence_vectors
    ):
        sentences, vectors = handbook_sentence_vectors
        results = {
            r.scheme: r
            for r in evaluate_compression(
                vectors, _queries(handbook_engine.embedder, sentences), 5, COMPRESSION_MATRYOSHKA_DIMENSIONS
            )
        }
        assert results["float32"].recall_at_k == 1.0
        assert results["int8"].compression_ratio == pytest.approx(4.0)
        assert results["int8"].recall_at_k > 0.9
        assert results["binary"].compression_ratio == pytest.approx(32.0)
        assert results["truncate_64"].compression_ratio == pytest.approx(4.0)

    def test_emulated_matryoshka_beats_naive_truncation(
        self, handbook_engine, handbook_sentence_vectors
    ):
        """Variance-ordered prefixes are the property Matryoshka training provides."""
        sentences, vectors = handbook_sentence_vectors
        rotation = PrefixRotation.fit(vectors)
        results = {
            r.scheme: r
            for r in evaluate_compression(
                vectors, _queries(handbook_engine.embedder, sentences), 5, (64,), rotation
            )
        }
        assert results["matryoshka_emulated_64"].recall_at_k > results["truncate_64"].recall_at_k + 0.2


class TestLateInteraction:
    def test_max_sim_is_one_for_identical_text_and_zero_when_empty(self, handbook_engine):
        index = LateInteractionIndex(handbook_engine.embedder)
        matrix = index._cache.matrix("canary release bake time")
        assert max_sim(matrix, matrix) == pytest.approx(1.0, abs=1e-5)
        assert max_sim(matrix, np.zeros((0, matrix.shape[1]), dtype=np.float32)) == 0.0

    def test_search_never_returns_unauthorized_chunks(self, handbook_engine, handbook_chunks, engineer, admin):
        index = LateInteractionIndex(handbook_engine.embedder)
        index.upsert(handbook_chunks)
        query = "base salary band L5 engineers"
        engineer_docs = {h.chunk.doc_id for h in index.search(query, engineer, 25)}
        admin_top = index.search(query, admin, 1)[0]
        assert "doc_hb_005" not in engineer_docs
        assert admin_top.chunk.doc_id == "doc_hb_005"

    def test_stores_one_vector_per_token_and_supports_delete(self, handbook_engine, handbook_chunks):
        index = LateInteractionIndex(handbook_engine.embedder)
        index.upsert(handbook_chunks)
        assert index.stored_vectors() > len(handbook_chunks) * 5  # far more than one per chunk
        index.delete_document("doc_hb_005")
        assert all(c.doc_id != "doc_hb_005" for c in index._chunks.values())

    def test_reranker_orders_by_maxsim_and_truncates(self, handbook_engine, handbook_chunks, engineer):
        candidates = handbook_engine.vector_store.search(
            handbook_engine.embedder.embed_query("on-call handoff Monday"), engineer, 8
        )
        ranked = LateInteractionReranker(handbook_engine.embedder).rerank(
            "on-call handoff Monday", candidates, top_k=3
        )
        assert len(ranked) == 3
        assert [r.score for r in ranked] == sorted((r.score for r in ranked), reverse=True)
        assert "Monday" in ranked[0].chunk.content
