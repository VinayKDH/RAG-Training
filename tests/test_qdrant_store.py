"""QdrantVectorStore adapter tests using qdrant-client's in-process mode (no Docker needed)."""

import pytest

qdrant_module = pytest.importorskip("qdrant_client")

from enterprise_rag.domain import UserPrincipal
from enterprise_rag.indexing import OkapiBM25Index, QdrantVectorStore
from enterprise_rag.ingestion import (
    IngestionPipeline,
    ParentChildChunker,
    load_enterprise_corpus,
)
from enterprise_rag.providers import DeterministicSemanticEmbedder

IN_MEMORY_LOCATION = ":memory:"


@pytest.fixture
def qdrant_store(monkeypatch: pytest.MonkeyPatch) -> tuple[QdrantVectorStore, object]:
    real_client_cls = qdrant_module.QdrantClient
    monkeypatch.setattr(
        qdrant_module,
        "QdrantClient",
        lambda *args, **kwargs: real_client_cls(IN_MEMORY_LOCATION),
    )
    embedder = DeterministicSemanticEmbedder()
    store = QdrantVectorStore(dimension=embedder.dimension)
    IngestionPipeline(ParentChildChunker(), embedder, store, OkapiBM25Index()).ingest_documents(
        load_enterprise_corpus()
    )
    return store, embedder


def test_qdrant_search_returns_authorized_chunks(qdrant_store) -> None:
    store, embedder = qdrant_store
    assert store.count() > 0

    sre = UserPrincipal(principal_id="sre", tenant_id="acme_corp", roles=frozenset({"sre"}))
    hits = store.search(
        embedder.embed_query("drain Raft leader ERR_SHARD_QUORUM_429"), sre, top_k=3
    )
    assert hits
    assert hits[0].chunk.doc_id == "doc_sre_002"


def test_qdrant_enforces_role_and_tenant_filters(qdrant_store) -> None:
    store, embedder = qdrant_store
    query_vec = embedder.embed_query("Q3 FY26 ARR gross margin finance")

    public = UserPrincipal(principal_id="p", tenant_id="acme_corp", roles=frozenset({"public"}))
    public_docs = {h.chunk.doc_id for h in store.search(query_vec, public, top_k=20)}
    assert "doc_fin_005" not in public_docs

    finance = UserPrincipal(
        principal_id="f", tenant_id="acme_corp", roles=frozenset({"finance_analyst"})
    )
    finance_docs = {h.chunk.doc_id for h in store.search(query_vec, finance, top_k=20)}
    assert "doc_fin_005" in finance_docs

    foreign_admin = UserPrincipal(
        principal_id="x", tenant_id="other_corp", roles=frozenset({"admin"})
    )
    assert store.search(query_vec, foreign_admin, top_k=20) == []
