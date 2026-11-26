"""Synthetic test sets, ablation, CI regression gate, query adapters and freshness."""

from datetime import date
from typing import ClassVar

import numpy as np
import pytest

from enterprise_rag import EnterpriseRAGOrchestrator
from enterprise_rag.constants import CRAG_STATUS_ABSTAINED, ROLE_ADMIN
from enterprise_rag.domain.models import AccessControlPolicy, Document
from enterprise_rag.evaluation.ablation import (
    AblationRunner,
    context_recall,
    evidence_reciprocal_rank,
)
from enterprise_rag.evaluation.regression_gate import RegressionGate
from enterprise_rag.evaluation.synthetic import (
    LLMQuestionWriter,
    SyntheticTestsetGenerator,
    copy_ratio,
)
from enterprise_rag.ingestion import load_golden_eval_dataset
from enterprise_rag.lab.retrieval_compare import build_strategy_runners
from enterprise_rag.retrieval.freshness import FreshnessPolicy
from enterprise_rag.training import (
    LinearQueryAdapter,
    load_query_log,
    mine_hard_negatives,
    split_query_log,
)
from tests.conftest import handbook_dir, make_principal


class TestHandbookCalibration:
    """Regression tests for thresholds that once abstained on perfectly good questions."""

    @pytest.mark.parametrize("question", ["Which team owns AuthGateway?", "Which team owns IndexCoordinator?"])
    def test_short_natural_questions_are_not_abstained(self, handbook_engine, engineer, question) -> None:
        result = handbook_engine.crag_engine.execute(question, engineer, 5)
        assert result.status != CRAG_STATUS_ABSTAINED and result.chunks

    def test_out_of_domain_question_abstains(self, handbook_engine, engineer) -> None:
        result = handbook_engine.crag_engine.execute(
            "What is the quantum coherence time of qubits on Mars?", engineer, 5
        )
        assert result.status == CRAG_STATUS_ABSTAINED

    def test_golden_set_is_fully_retrieved_by_the_hybrid_pipeline(self, handbook_engine) -> None:
        row = AblationRunner({"hybrid": build_strategy_runners(handbook_engine)["hybrid"]}, 5).run(
            load_golden_eval_dataset(handbook_dir())
        )[0]
        assert row.recall_at_k == 1.0 and row.mrr == 1.0


class TestSyntheticTestset:
    def test_generation_is_deterministic_and_well_formed(self, handbook_chunks) -> None:
        first = SyntheticTestsetGenerator(seed=7).generate(handbook_chunks, variants=2)
        second = SyntheticTestsetGenerator(seed=7).generate(handbook_chunks, variants=2)
        assert [c.question for c in first] == [c.question for c in second]
        assert len(first) > 10
        assert len({c.question.lower() for c in first}) == len(first)
        golden = first[0].to_golden()
        assert set(golden) == set(load_golden_eval_dataset(handbook_dir())[0])

    def test_cases_run_as_a_role_that_may_read_the_source(self, handbook_chunks) -> None:
        by_id = {c.chunk_id: c for c in handbook_chunks}
        for case in SyntheticTestsetGenerator().generate(handbook_chunks):
            source = by_id[case.source_chunk_id]
            assert case.tenant_id == source.acl.tenant_id
            assert set(case.roles) <= source.acl.allowed_roles
            if source.acl.allowed_roles - {ROLE_ADMIN}:
                assert ROLE_ADMIN not in case.roles

    def test_leakage_filter_rejects_questions_that_copy_the_answer(self, handbook_chunks) -> None:
        class CopyingWriter:
            def write(self, chunk, sentence, variant):
                return sentence

        assert SyntheticTestsetGenerator(writer=CopyingWriter()).generate(handbook_chunks) == []
        assert copy_ratio("a completely different question", "Canary releases must bake for 45 minutes") < 0.2

    def test_llm_writer_uses_the_first_line_of_the_model_reply(self, handbook_chunks) -> None:
        class StubLLM:
            model_name = "stub"

            def generate(self, system_prompt, user_prompt):
                return "How long is the bake?\nExtra commentary"

        writer = LLMQuestionWriter(StubLLM())
        assert writer.write(handbook_chunks[0], "any sentence", 0) == "How long is the bake?"

    def test_generated_cases_are_answerable_by_the_pipeline(self, handbook_engine, handbook_chunks) -> None:
        cases = [c.to_golden() for c in SyntheticTestsetGenerator().generate(handbook_chunks)]
        row = AblationRunner({"hybrid": build_strategy_runners(handbook_engine)["hybrid"]}, 5).run(cases)[0]
        assert row.recall_at_k > 0.9


class TestAblation:
    def test_metric_helpers(self, handbook_engine, engineer) -> None:
        hits = build_strategy_runners(handbook_engine)["sparse"]("canary bake time", engineer, 5)
        assert evidence_reciprocal_rank(hits, ["canary"]) > 0
        assert evidence_reciprocal_rank(hits, ["definitely-not-present-token"]) == 0.0
        assert context_recall(hits, ["canary", "zzz-missing"]) == 0.5
        assert context_recall(hits, []) == 1.0

    def test_runner_scores_every_strategy_and_breaks_down_by_category(self, handbook_engine) -> None:
        cases = load_golden_eval_dataset(handbook_dir())
        rows = AblationRunner(build_strategy_runners(handbook_engine), 5).run(cases)
        assert {r.strategy for r in rows} == {"dense", "sparse", "rrf", "hybrid", "graph"}
        by_name = {r.strategy: r for r in rows}
        assert by_name["hybrid"].recall_at_k > by_name["graph"].recall_at_k
        assert "freshness" in by_name["hybrid"].evidence_mrr_by_category

    def test_restricted_case_only_succeeds_for_the_privileged_role(self, handbook_engine) -> None:
        case = next(c for c in load_golden_eval_dataset(handbook_dir()) if c["category"] == "restricted")
        runners = {"hybrid": build_strategy_runners(handbook_engine)["hybrid"]}
        assert AblationRunner(runners, 5).run([case])[0].recall_at_k == 1.0
        denied = {**case, "roles": ["engineer"]}
        assert AblationRunner(runners, 5).run([denied])[0].recall_at_k == 0.0


class TestRegressionGate:
    BASE: ClassVar[dict[str, float]] = {"recall_at_k": 0.95, "mrr": 0.90}

    def test_passes_within_tolerance_and_reports_deltas(self) -> None:
        result = RegressionGate(0.02).check(self.BASE, {"recall_at_k": 0.94, "mrr": 0.93})
        assert result.passed and result.deltas == {"recall_at_k": -0.01, "mrr": 0.03}

    def test_fails_on_a_real_drop_and_names_the_metric(self) -> None:
        result = RegressionGate(0.02).check(self.BASE, {"recall_at_k": 0.70, "mrr": 0.90})
        assert not result.passed and "recall_at_k" in result.failures[0]

    def test_missing_metric_fails_closed(self) -> None:
        assert not RegressionGate().check(self.BASE, {"mrr": 0.9}).passed

    def test_baseline_round_trips_through_disk(self, tmp_path) -> None:
        path = tmp_path / "baseline.json"
        RegressionGate.save_baseline(path, self.BASE)
        assert RegressionGate.load_baseline(path) == self.BASE


class TestQueryAdapter:
    @pytest.fixture
    def setup(self, handbook_engine, handbook_chunks):
        split = split_query_log(load_query_log(handbook_dir(), handbook_chunks))
        corpus = np.vstack([handbook_engine.vector_store.get_vector(c.chunk_id) for c in handbook_chunks])
        index = {c.chunk_id: i for i, c in enumerate(handbook_chunks)}

        def encode(entries):
            vectors = handbook_engine.embedder.embed_documents([e.query for e in entries])
            return vectors, [index[e.chunk_id] for e in entries]

        return split, corpus, encode

    @staticmethod
    def _mrr(queries, positives, corpus) -> float:
        ranks = [1 / (1 + int((row > row[p]).sum())) for row, p in zip(queries @ corpus.T, positives, strict=True)]
        return float(np.mean(ranks))

    def test_split_separates_trained_topics_from_unseen_ones(self, setup) -> None:
        split, _, _ = setup
        trained = {e.chunk_id for e in split.train}
        assert split.train and split.seen_test and split.unseen_test
        assert {e.chunk_id for e in split.seen_test} <= trained
        assert not {e.chunk_id for e in split.unseen_test} & trained

    def test_training_reduces_loss_and_helps_new_phrasings_of_trained_topics(self, setup) -> None:
        split, corpus, encode = setup
        train_q, train_p = encode(split.train)
        test_q, test_p = encode(split.seen_test)
        adapter = LinearQueryAdapter(corpus.shape[1])
        report = adapter.fit(train_q, corpus, train_p)
        assert report.final_loss < report.initial_loss / 5
        assert self._mrr(adapter.transform(test_q), test_p, corpus) > self._mrr(test_q, test_p, corpus) + 0.2

    def test_adapter_can_hurt_unseen_topics_and_blending_limits_the_damage(self, setup) -> None:
        split, corpus, encode = setup
        train_q, train_p = encode(split.train)
        unseen_q, unseen_p = encode(split.unseen_test)
        adapter = LinearQueryAdapter(corpus.shape[1])
        adapter.fit(train_q, corpus, train_p)
        base = self._mrr(unseen_q, unseen_p, corpus)
        full = self._mrr(adapter.transform(unseen_q), unseen_p, corpus)
        blended = self._mrr(adapter.transform(unseen_q, blend=0.3), unseen_p, corpus)
        assert full < base  # the cost of specialising
        assert blended > full

    def test_untrained_adapter_is_the_identity_and_zero_blend_changes_nothing(self, setup) -> None:
        split, corpus, encode = setup
        queries, _ = encode(split.train)
        adapter = LinearQueryAdapter(corpus.shape[1])
        assert np.allclose(adapter.transform(queries), queries, atol=1e-5)
        adapter.fit(queries, corpus, [0] * len(queries), epochs=3)
        assert np.allclose(adapter.transform(queries, blend=0.0), queries, atol=1e-5)

    def test_hard_negatives_exclude_the_positive_and_rank_by_score(self, setup) -> None:
        split, corpus, encode = setup
        queries, positives = encode(split.train)
        mined = mine_hard_negatives(queries, corpus, positives, 3)
        for row, positive, negatives in zip(queries @ corpus.T, positives, mined, strict=True):
            assert positive not in negatives and len(negatives) == 3
            assert list(row[negatives]) == sorted(row[negatives], reverse=True)

    def test_unknown_evidence_is_reported(self, handbook_chunks, tmp_path) -> None:
        (tmp_path / "query_log.json").write_text('[{"query": "q", "evidence": "nonexistent text", "unseen_topic": false}]')
        with pytest.raises(ValueError, match="nonexistent text"):
            load_query_log(tmp_path, handbook_chunks)


class TestFreshness:
    @staticmethod
    def _doc(doc_id: str, text: str, roles: set[str], **metadata: str) -> Document:
        return Document(
            doc_id=doc_id,
            title=doc_id,
            content=f"# Policy\n{text}",
            acl=AccessControlPolicy("acme_corp", "internal", frozenset(roles)),
            metadata=metadata,
        )

    def test_superseded_policy_is_hidden_from_readers_who_can_see_the_new_one(
        self, handbook_engine, engineer
    ) -> None:
        results = handbook_engine.vector_store.search(
            handbook_engine.embedder.embed_query("Friday production deployment cutoff time"), engineer, 6
        )
        assert {"doc_hb_003", "doc_hb_004"} <= {r.chunk.doc_id for r in results}
        policy = FreshnessPolicy.from_authorized_chunks(
            handbook_engine.vector_store.all_authorized_chunks(engineer)
        )
        kept = {r.chunk.doc_id for r in policy.apply(results, date(2026, 11, 26))}
        assert "doc_hb_003" not in kept and "doc_hb_004" in kept

    def test_old_policy_stays_visible_if_the_reader_cannot_see_its_replacement(self) -> None:
        engine = EnterpriseRAGOrchestrator()
        engine.ingest(
            [
                self._doc("old", "Deploys stop at 14:00 on Fridays.", {"employee"}, effective_date="2024-01-01"),
                self._doc("new", "Deploys stop at 12:00 on Fridays.", {"admin"}, effective_date="2026-01-01", supersedes="old"),
            ]
        )
        reader = make_principal("employee")
        policy = FreshnessPolicy.from_authorized_chunks(engine.vector_store.all_authorized_chunks(reader))
        results = engine.vector_store.search(engine.embedder.embed_query("Friday deploy cutoff"), reader, 5)
        assert {r.chunk.doc_id for r in policy.apply(results, date(2026, 6, 1))} == {"old"}

    def test_recency_decay_prefers_newer_documents(self) -> None:
        engine = EnterpriseRAGOrchestrator()
        engine.ingest(
            [
                self._doc("older", "The review meeting happens weekly on Tuesdays.", {"employee"}, effective_date="2019-01-01"),
                self._doc("newer", "The review meeting happens weekly on Tuesdays.", {"employee"}, effective_date="2026-01-01"),
            ]
        )
        reader = make_principal("employee")
        results = engine.vector_store.search(engine.embedder.embed_query("weekly review meeting Tuesdays"), reader, 5)
        ranked = FreshnessPolicy(set(), half_life_days=365, recency_weight=0.5).apply(results, date(2026, 6, 1))
        assert ranked[0].chunk.doc_id == "newer"
        assert ranked[0].score > ranked[1].score

    def test_missing_or_malformed_dates_are_ignored(self) -> None:
        engine = EnterpriseRAGOrchestrator()
        engine.ingest([self._doc("odd", "Text about policy dates here.", {"employee"}, effective_date="not-a-date")])
        reader = make_principal("employee")
        results = engine.vector_store.search(engine.embedder.embed_query("policy dates"), reader, 3)
        assert FreshnessPolicy(set()).apply(results, date(2026, 1, 1))[0].score == results[0].score
