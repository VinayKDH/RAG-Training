"""RAPTOR summary trees (including their security properties) and context engineering."""

import pytest

from enterprise_rag.advanced.raptor import (
    ExtractiveSummarizer,
    LLMSummarizer,
    RaptorTreeBuilder,
    kmeans_labels,
)
from enterprise_rag.constants import (
    ATTRIBUTION_STATUS_MISCITED,
    ATTRIBUTION_STATUS_SUPPORTED,
    ATTRIBUTION_STATUS_UNCITED,
    ATTRIBUTION_STATUS_UNSUPPORTED,
)
from enterprise_rag.context import (
    CitationVerifier,
    ExtractiveCompressor,
    estimate_tokens,
    reorder_for_attention,
    truncate_to_budget,
)
from enterprise_rag.domain.models import ScoredChunk


@pytest.fixture(scope="module")
def tree(handbook_engine, handbook_chunks):
    builder = RaptorTreeBuilder(handbook_engine.embedder, ExtractiveSummarizer(handbook_engine.embedder))
    return builder.build(handbook_chunks)


class TestRaptor:
    def test_builds_multiple_levels_from_leaf_chunks(self, tree, handbook_chunks):
        levels = tree.levels()
        assert 1 in levels and 2 in levels
        assert levels[1] < len(handbook_chunks)  # compression happened

    def test_summaries_never_widen_access(self, tree, handbook_chunks):
        assert tree.acl_violations(handbook_chunks) == []

    def test_restricted_content_stays_in_its_own_partition(self, tree, engineer, admin):
        """The salary document must never leak into a summary an engineer can search."""
        visible = tree.search("salary band compensation equity refresh", engineer, 50)
        assert visible, "engineer should still see ordinary summaries"
        assert all("215000" not in hit.chunk.content for hit in visible)
        assert all(hit.chunk.acl.classification != "restricted" for hit in visible)
        admin_texts = " ".join(h.chunk.content for h in tree.search("salary band L5", admin, 50))
        assert "175000" in admin_texts or "215000" in admin_texts

    def test_summary_nodes_carry_provenance(self, tree):
        node = next(iter(tree.nodes.values()))
        assert node.chunk.metadata["source_doc_ids"]
        assert node.chunk.section_path.startswith("RAPTOR/L")
        assert node.child_ids

    def test_invalidate_documents_drops_dependent_summaries(self, handbook_engine, handbook_chunks):
        local = RaptorTreeBuilder(
            handbook_engine.embedder, ExtractiveSummarizer(handbook_engine.embedder)
        ).build(handbook_chunks)
        before = len(local.nodes)
        dropped = local.invalidate_documents({"doc_hb_001"})
        assert dropped > 0 and len(local.nodes) == before - dropped
        assert all("doc_hb_001" not in n.chunk.metadata["source_doc_ids"] for n in local.nodes.values())

    def test_search_with_leaves_fuses_both_pools(self, tree, handbook_engine, engineer):
        leaves = handbook_engine.vector_store.search(
            handbook_engine.embedder.embed_query("deployment safety"), engineer, 5
        )
        fused = tree.search_with_leaves("deployment safety", engineer, leaves, top_k=6)
        assert fused and len(fused) <= 6

    def test_kmeans_is_deterministic_and_respects_k(self, handbook_engine, handbook_chunks):
        vectors = handbook_engine.embedder.embed_documents([c.content for c in handbook_chunks])
        first, second = kmeans_labels(vectors, 4), kmeans_labels(vectors, 4)
        assert first == second and len(set(first)) <= 4

    def test_extractive_summarizer_caps_sentences(self, handbook_engine):
        text = " ".join(f"Sentence number {i} talks about topic {i}." for i in range(12))
        summary = ExtractiveSummarizer(handbook_engine.embedder, max_sentences=3).summarize([text])
        assert summary.count("Sentence number") == 3

    def test_llm_summarizer_delegates_to_the_provider(self):
        class StubLLM:
            model_name = "stub"

            def generate(self, system_prompt: str, user_prompt: str) -> str:
                assert "passage one" in user_prompt
                return "  A tidy summary.  "

        assert LLMSummarizer(StubLLM()).summarize(["passage one", "passage two"]) == "A tidy summary."


class TestContextEngineering:
    def test_reorder_puts_best_at_edges_and_worst_in_the_middle(self):
        assert reorder_for_attention([1, 2, 3, 4, 5]) == [1, 3, 5, 4, 2]
        assert reorder_for_attention([]) == []
        assert reorder_for_attention(["only"]) == ["only"]

    def test_token_estimate_and_truncation_respect_budget(self, handbook_engine, engineer):
        hits = handbook_engine.hybrid_retriever.retrieve(["deployment canary rollback"], engineer, top_k_final=5)
        budget = 120
        kept = truncate_to_budget(hits, budget)
        assert sum(estimate_tokens(h.chunk.generation_text) for h in kept) <= budget
        assert estimate_tokens("one two three four") == 6

    def test_compression_fits_budget_keeps_the_answer_and_preserves_ids(
        self, handbook_engine, engineer
    ):
        query = "How long must Tier 1 canary releases bake before promotion?"
        hits = handbook_engine.hybrid_retriever.retrieve([query], engineer, top_k_final=5)
        outcome = ExtractiveCompressor(handbook_engine.embedder).compress(query, hits, 40)
        assert outcome.tokens_after <= 40 < outcome.tokens_before
        assert outcome.savings_ratio > 0.3
        assert "45 minutes" in " ".join(c.chunk.content for c in outcome.chunks)
        assert {c.chunk.chunk_id for c in outcome.chunks} <= {h.chunk.chunk_id for h in hits}
        assert all(c.chunk.metadata["compressed"] for c in outcome.chunks)

    def test_compression_of_nothing_is_a_no_op(self, handbook_engine):
        outcome = ExtractiveCompressor(handbook_engine.embedder).compress("anything", [], 50)
        assert outcome.chunks == [] and outcome.tokens_after == 0


class TestCitationVerifier:
    @staticmethod
    def _evidence(handbook_engine, engineer) -> list[ScoredChunk]:
        return handbook_engine.hybrid_retriever.retrieve(
            ["on-call handoff Monday 10:00 UTC escalate 15 minutes"], engineer, top_k_final=5
        )

    def test_flags_each_failure_mode(self, handbook_engine, engineer):
        evidence = self._evidence(handbook_engine, engineer)
        oncall = next(e for e in evidence if "Monday" in e.chunk.content)
        other = next(e for e in evidence if e.chunk.chunk_id != oncall.chunk.chunk_id)
        answer = (
            f"Rotations hand off every Monday at 10:00 UTC [{oncall.chunk.chunk_id}]. "
            f"Rotations hand off every Monday at 10:00 UTC [{other.chunk.chunk_id}]. "
            "Rotations hand off every Monday at 10:00 UTC. "
            "The CEO personally approves every deployment on Saturdays [fake_id]."
        )
        report = CitationVerifier().verify(answer, evidence)
        statuses = [s.status for s in report.sentences]
        assert statuses == [
            ATTRIBUTION_STATUS_SUPPORTED,
            ATTRIBUTION_STATUS_MISCITED,
            ATTRIBUTION_STATUS_UNCITED,
            ATTRIBUTION_STATUS_UNSUPPORTED,
        ]
        assert report.citation_precision == pytest.approx(1 / 3)
        assert report.citation_recall == pytest.approx(1 / 4)
        assert len(report.problems) == 3

    def test_accepts_citations_written_after_the_full_stop(self, handbook_engine, engineer):
        evidence = self._evidence(handbook_engine, engineer)
        oncall = next(e for e in evidence if "Monday" in e.chunk.content)
        report = CitationVerifier().verify(
            f"Rotations hand off every Monday at 10:00 UTC. [{oncall.chunk.chunk_id}]", evidence
        )
        assert [s.status for s in report.sentences] == [ATTRIBUTION_STATUS_SUPPORTED]

    def test_empty_answer_is_vacuously_perfect(self):
        report = CitationVerifier().verify("", [])
        assert report.citation_precision == 1.0 and report.citation_recall == 1.0
