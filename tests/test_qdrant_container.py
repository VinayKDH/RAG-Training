"""Integration test against a running Qdrant server (the Docker container from infra/docker-compose.yml).

Skipped unless the server answers at RAG_QDRANT_URL, so the default offline test run needs no Docker.
Start the container with: docker compose -f infra/docker-compose.yml up -d qdrant
"""

import os
import warnings

import pytest

from enterprise_rag.constants import DEFAULT_QDRANT_URL

qdrant_client = pytest.importorskip("qdrant_client")

from enterprise_rag.domain.models import UserPrincipal
from enterprise_rag.indexing import OkapiBM25Index, QdrantVectorStore
from enterprise_rag.ingestion import (
    IngestionPipeline,
    ParentChildChunker,
    load_enterprise_corpus,
)
from enterprise_rag.providers import DeterministicSemanticEmbedder

QDRANT_URL = os.environ.get("RAG_QDRANT_URL", DEFAULT_QDRANT_URL)
TEST_COLLECTION = "enterprise_knowledge_container_test"


def _server_reachable() -> bool:
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            client = qdrant_client.QdrantClient(url=QDRANT_URL, timeout=2)
            client.get_collections()
            client.close()
        return True
    except (
        OSError,
        qdrant_client.http.exceptions.ResponseHandlingException,
        qdrant_client.http.exceptions.UnexpectedResponse,
    ):
        return False


pytestmark = pytest.mark.skipif(not _server_reachable(), reason=f"no Qdrant server at {QDRANT_URL}")


@pytest.fixture
def container_store() -> QdrantVectorStore:
    embedder = DeterministicSemanticEmbedder()
    store = QdrantVectorStore(
        dimension=embedder.dimension, url=QDRANT_URL, collection_name=TEST_COLLECTION
    )
    IngestionPipeline(ParentChildChunker(), embedder, store, OkapiBM25Index()).ingest_documents(
        load_enterprise_corpus(), force=True
    )
    yield store
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        qdrant_client.QdrantClient(url=QDRANT_URL).delete_collection(TEST_COLLECTION)


def test_container_ingests_and_enforces_rbac(container_store: QdrantVectorStore) -> None:
    assert container_store.count() > 0
    query = DeterministicSemanticEmbedder().embed_query("ERR_SHARD_QUORUM_429 drain timeout")
    engineer = UserPrincipal(
        principal_id="eng", tenant_id="acme_corp", roles=frozenset({"engineer"})
    )
    visitor = UserPrincipal(
        principal_id="pub", tenant_id="acme_corp", roles=frozenset({"public_visitor"})
    )

    engineer_hits = container_store.search(query, engineer, 3)
    assert engineer_hits, "engineer should retrieve SRE runbook evidence"
    assert container_store.search(query, visitor, 3) == []
