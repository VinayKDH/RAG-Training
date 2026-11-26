"""Regression tests for graph ACL leakage, stale chunks on re-ingest and cache invalidation."""

import pytest

from enterprise_rag import EnterpriseRAGOrchestrator, UserPrincipal
from enterprise_rag.config import RAGSettings
from enterprise_rag.domain.models import AccessControlPolicy, Document
from enterprise_rag.ingestion import load_enterprise_corpus

TENANT = "acme_corp"


def _principal(*roles: str) -> UserPrincipal:
    return UserPrincipal(principal_id="tester", tenant_id=TENANT, roles=frozenset(roles))


def _doc(doc_id: str, body: str, roles: set[str], classification: str = "internal") -> Document:
    return Document(
        doc_id=doc_id,
        title=f"Doc {doc_id}",
        content=body,
        acl=AccessControlPolicy(
            tenant_id=TENANT,
            classification=classification,
            allowed_roles=frozenset(roles),
        ),
    )


@pytest.fixture
def orchestrator() -> EnterpriseRAGOrchestrator:
    engine = EnterpriseRAGOrchestrator(RAGSettings(vector_backend="memory"))
    engine.ingest(load_enterprise_corpus())
    return engine


class TestGraphAccessControl:
    def test_restricted_entities_never_reach_public_callers(
        self, orchestrator: EnterpriseRAGOrchestrator
    ) -> None:
        _, public_entities = orchestrator.graph_rag.retrieve_graph_context(
            "What does SEC-RAG-04 require?", _principal("public")
        )
        _, auditor_entities = orchestrator.graph_rag.retrieve_graph_context(
            "What does SEC-RAG-04 require?", _principal("security_auditor")
        )
        assert public_entities == []
        assert "SEC-RAG-04" in auditor_entities

    def test_exported_view_contains_only_authorized_entities(
        self, orchestrator: EnterpriseRAGOrchestrator
    ) -> None:
        public_view = orchestrator.graph_rag.export_view(_principal("public"))
        auditor_view = orchestrator.graph_rag.export_view(_principal("security_auditor"))
        public_ids = {n.entity_id for n in public_view.nodes}
        auditor_ids = {n.entity_id for n in auditor_view.nodes}
        assert "sec-rag-04" not in public_ids
        assert "sec-rag-04" in auditor_ids
        assert public_ids < auditor_ids

    def test_edges_only_connect_visible_nodes(self, orchestrator: EnterpriseRAGOrchestrator) -> None:
        view = orchestrator.graph_rag.export_view(_principal("public"))
        node_ids = {n.entity_id for n in view.nodes}
        assert all(e.source in node_ids and e.target in node_ids for e in view.edges)


class TestReingestion:
    def test_changed_text_replaces_stale_chunks(self) -> None:
        engine = EnterpriseRAGOrchestrator(RAGSettings(vector_backend="memory"))
        reader = _principal("public")
        engine.ingest([_doc("d1", "The ZetaService retry limit is 3 attempts.", {"public"})])
        engine.ingest([_doc("d1", "The ZetaService retry limit is 9 attempts.", {"public"})])

        contents = [c.content for c in engine.vector_store.all_authorized_chunks(reader)]
        assert any("9 attempts" in c for c in contents)
        assert not any("3 attempts" in c for c in contents)
        assert engine.vector_store.count() == len(contents)

    def test_acl_only_change_is_applied(self) -> None:
        engine = EnterpriseRAGOrchestrator(RAGSettings(vector_backend="memory"))
        body = "The ZetaService failover password rotation runs nightly."
        engine.ingest([_doc("d1", body, {"public"})])
        assert engine.vector_store.all_authorized_chunks(_principal("public"))

        reclassified = engine.ingest([_doc("d1", body, {"admin"}, classification="restricted")])

        assert reclassified > 0
        assert engine.vector_store.all_authorized_chunks(_principal("public")) == []
        assert engine.vector_store.all_authorized_chunks(_principal("admin"))

    def test_unchanged_document_is_skipped(self) -> None:
        engine = EnterpriseRAGOrchestrator(RAGSettings(vector_backend="memory"))
        doc = _doc("d1", "The ZetaService retry limit is 3 attempts.", {"public"})
        assert engine.ingest([doc]) > 0
        assert engine.ingest([doc]) == 0

    def test_bm25_forgets_removed_terms(self) -> None:
        engine = EnterpriseRAGOrchestrator(RAGSettings(vector_backend="memory"))
        engine.ingest([_doc("d1", "Quokkaphrase appears only in the first version.", {"public"})])
        engine.ingest([_doc("d1", "Completely different second version text here.", {"public"})])

        hits = engine.bm25_index.search("Quokkaphrase", _principal("public"), top_k=3)
        assert hits == [] or all("quokkaphrase" not in h.chunk.content.lower() for h in hits)

    def test_graph_drops_entities_of_replaced_document(self) -> None:
        engine = EnterpriseRAGOrchestrator(RAGSettings(vector_backend="memory"))
        engine.ingest([_doc("d1", "`AlphaWorker` depends on `BetaQueue` for jobs.", {"public"})])
        engine.ingest([_doc("d1", "`GammaWorker` depends on `DeltaQueue` for jobs.", {"public"})])

        ids = {n.entity_id for n in engine.graph_rag.export_view(_principal("public")).nodes}
        assert {"gammaworker", "deltaqueue"} <= ids
        assert not ids & {"alphaworker", "betaqueue"}


class TestCacheInvalidation:
    def test_new_knowledge_invalidates_cached_answers(self) -> None:
        engine = EnterpriseRAGOrchestrator(RAGSettings(vector_backend="memory"))
        reader = _principal("public")
        question = "What is the ZetaService retry limit?"
        engine.ingest([_doc("d1", "The ZetaService retry limit is 3 attempts.", {"public"})])

        first = engine.query(question, reader)
        assert engine.query(question, reader).cache_hit is True
        assert "3" in first.answer

        engine.ingest([_doc("d1", "The ZetaService retry limit is 9 attempts.", {"public"})])
        refreshed = engine.query(question, reader)

        assert refreshed.cache_hit is False
        assert "9" in refreshed.answer


class TestCatalog:
    def test_catalog_lists_only_readable_documents(
        self, orchestrator: EnterpriseRAGOrchestrator
    ) -> None:
        public_ids = {r.doc_id for r in orchestrator.catalog.readable_by(_principal("public"))}
        finance_ids = {
            r.doc_id for r in orchestrator.catalog.readable_by(_principal("finance_analyst"))
        }
        all_ids = {r.doc_id for r in orchestrator.catalog.all_records()}
        assert public_ids < all_ids
        assert finance_ids - public_ids


class TestDeleteAndReset:
    def test_delete_document_removes_it_everywhere(self) -> None:
        engine = EnterpriseRAGOrchestrator(RAGSettings(vector_backend="memory"))
        engine.ingest([_doc("d1", "`AlphaWorker` depends on `BetaQueue` for jobs.", {"public"})])
        engine.delete_document("d1")

        reader = _principal("public")
        assert engine.vector_store.count() == 0
        assert engine.catalog.get("d1") is None
        assert engine.graph_rag.export_view(reader).nodes == []
        # fingerprint forgotten: the same document can be indexed again
        assert engine.ingest([_doc("d1", "`AlphaWorker` depends on `BetaQueue` for jobs.", {"public"})]) > 0

    def test_reset_restores_reference_corpus_and_acls(self) -> None:
        from enterprise_rag.lab import reset_to_reference_corpus

        engine = EnterpriseRAGOrchestrator(RAGSettings(vector_backend="memory"))
        engine.ingest(load_enterprise_corpus())
        baseline = engine.vector_store.count()
        original = engine.catalog.get("doc_api_003")
        assert original is not None

        engine.ingest([_doc("doc_api_003", original.content, {"admin"}, classification="restricted")])
        engine.ingest([_doc("learner_doc", "Temporary learner note about QuokkaService.", {"public"})])
        visible_to_public = {r.doc_id for r in engine.catalog.readable_by(_principal("public"))}
        assert "doc_api_003" not in visible_to_public  # the experiment really changed access
        summary = reset_to_reference_corpus(engine)

        assert summary.removed_documents == 1
        assert engine.catalog.get("learner_doc") is None
        assert engine.vector_store.count() == baseline
        restored = engine.catalog.get("doc_api_003")
        assert restored is not None and restored.acl.classification == "public"
