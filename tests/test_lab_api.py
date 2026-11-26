"""HTTP-level tests for the learner-lab endpoints, ingest authorization and the lab gate."""

from collections.abc import Iterator
from typing import ClassVar

import pytest
from fastapi.testclient import TestClient

from apps.api.dependencies import get_orchestrator
from apps.api.main import app, create_app
from enterprise_rag import EnterpriseRAGOrchestrator
from enterprise_rag.config import RAGSettings
from enterprise_rag.constants import (
    HEADER_TENANT_ID,
    HEADER_USER_ROLES,
    ROUTE_INGEST,
    ROUTE_LAB_PREFIX,
    ROUTE_QUERY,
)
from enterprise_rag.ingestion import load_enterprise_corpus

LAB = ROUTE_LAB_PREFIX
client = TestClient(app)


def as_roles(roles: str, tenant: str = "acme_corp") -> dict[str, str]:
    return {HEADER_TENANT_ID: tenant, HEADER_USER_ROLES: roles}


class TestLabConfig:
    def test_config_exposes_catalogs(self) -> None:
        body = client.get(f"{LAB}/config").json()
        assert body["lab_mode"] is True
        assert len(body["personas"]) >= 6
        assert body["default_persona_id"] in {p["persona_id"] for p in body["personas"]}
        assert {s["strategy_id"] for s in body["retrieval_strategies"]} >= {"dense", "sparse"}
        step_personas = {s["persona_id"] for s in body["tour_steps"]}
        assert step_personas <= {p["persona_id"] for p in body["personas"]}


class TestDocumentsAndRBAC:
    def test_listing_only_shows_readable_documents(self) -> None:
        public = {d["doc_id"] for d in client.get(f"{LAB}/documents", headers=as_roles("public")).json()}
        finance = {
            d["doc_id"]
            for d in client.get(f"{LAB}/documents", headers=as_roles("finance_analyst")).json()
        }
        assert "doc_fin_005" not in public
        assert "doc_fin_005" in finance

    def test_forbidden_and_missing_documents_are_indistinguishable(self) -> None:
        forbidden = client.get(f"{LAB}/documents/doc_fin_005", headers=as_roles("public"))
        missing = client.get(f"{LAB}/documents/does_not_exist", headers=as_roles("public"))
        assert forbidden.status_code == missing.status_code == 404
        assert forbidden.json() == missing.json()

    def test_other_tenant_admin_cannot_read_anything(self) -> None:
        resp = client.get(f"{LAB}/documents", headers=as_roles("admin", tenant="globex_inc"))
        assert resp.json() == []

    def test_access_matrix_shape(self) -> None:
        body = client.get(f"{LAB}/access-matrix").json()
        persona_ids = {p["persona_id"] for p in body["personas"]}
        assert body["rows"] and all(set(r["access"]) == persona_ids for r in body["rows"])


class TestCompareAndChunking:
    def test_compare_has_all_lanes(self) -> None:
        resp = client.post(
            f"{LAB}/compare", json={"question": "ERR_SHARD_QUORUM_429"}, headers=as_roles("sre")
        )
        assert resp.status_code == 200
        lanes = {lane["strategy_id"] for lane in resp.json()["lanes"]}
        assert lanes == {"dense", "sparse", "rrf", "hybrid", "graph"}

    def test_chunk_preview_from_text_and_from_document(self) -> None:
        text = "# Title\n\nSome reasonably long paragraph " + "word " * 120
        from_text = client.post(
            f"{LAB}/chunk-preview",
            json={"text": text, "chunker_id": "fixed", "chunk_size": 40, "overlap": 5},
            headers=as_roles("public"),
        )
        assert from_text.status_code == 200 and from_text.json()["chunk_count"] >= 3

        from_doc = client.post(
            f"{LAB}/chunk-preview",
            json={"doc_id": "doc_api_003", "chunker_id": "structure"},
            headers=as_roles("public"),
        )
        assert from_doc.status_code == 200

    def test_chunk_preview_cannot_read_forbidden_document(self) -> None:
        resp = client.post(
            f"{LAB}/chunk-preview",
            json={"doc_id": "doc_fin_005", "chunker_id": "fixed"},
            headers=as_roles("public"),
        )
        assert resp.status_code == 404

    @pytest.mark.parametrize(
        "payload",
        [
            {"chunker_id": "fixed"},
            {"chunker_id": "fixed", "text": "x" * 50, "doc_id": "doc_api_003"},
            {"chunker_id": "bogus", "text": "x" * 50},
        ],
    )
    def test_invalid_preview_requests_are_rejected(self, payload: dict[str, str]) -> None:
        assert client.post(f"{LAB}/chunk-preview", json=payload).status_code == 422


class TestGraphEndpoint:
    def test_graph_never_exposes_restricted_entities(self) -> None:
        public = client.get(f"{LAB}/graph", headers=as_roles("public")).json()
        auditor = client.get(f"{LAB}/graph", headers=as_roles("security_auditor")).json()
        assert "sec-rag-04" not in {n["entity_id"] for n in public["nodes"]}
        assert "sec-rag-04" in {n["entity_id"] for n in auditor["nodes"]}

    def test_question_marks_seed_nodes(self) -> None:
        body = client.get(
            f"{LAB}/graph", params={"question": "Who owns BillingGateway?"}, headers=as_roles("engineer")
        ).json()
        assert "billinggateway" in body["seeds"]
        assert any(n["is_seed"] and n["score"] > 0 for n in body["nodes"])


class TestQueryPayload:
    def test_query_returns_retrieved_chunks_with_channel_scores(self) -> None:
        body = client.post(
            ROUTE_QUERY,
            json={"question": "How do I drain a Raft leader during ERR_SHARD_QUORUM_429?", "use_cache": False},
            headers=as_roles("sre"),
        ).json()
        assert body["retrieved"], "learner UI needs the retrieved chunks"
        assert {"channel", "dense_score", "sparse_score"} <= body["retrieved"][0].keys()


class TestIngestAuthorization:
    DOC: ClassVar[dict[str, object]] = {
        "doc_id": "doc_lab_new",
        "title": "Lab note",
        "content": "The QuokkaService retry limit is 11 attempts per request.",
        "tenant_id": "acme_corp",
        "classification": "internal",
        "allowed_roles": ["employee"],
    }

    def test_non_admin_cannot_ingest(self) -> None:
        resp = client.post(ROUTE_INGEST, json={"documents": [self.DOC]}, headers=as_roles("engineer"))
        assert resp.status_code == 403

    def test_admin_cannot_write_into_another_tenant(self) -> None:
        resp = client.post(
            ROUTE_INGEST,
            json={"documents": [self.DOC]},
            headers=as_roles("admin", tenant="globex_inc"),
        )
        assert resp.status_code == 403

    def test_admin_can_ingest_into_own_tenant(self) -> None:
        resp = client.post(ROUTE_INGEST, json={"documents": [self.DOC]}, headers=as_roles("admin"))
        assert resp.status_code == 200
        assert resp.json()["chunks_indexed"] > 0


@pytest.fixture
def lab_disabled_client() -> Iterator[TestClient]:
    engine = EnterpriseRAGOrchestrator(RAGSettings(lab_mode=False))
    engine.ingest(load_enterprise_corpus())
    disabled_app = create_app(RAGSettings(lab_mode=False))
    disabled_app.dependency_overrides[get_orchestrator] = lambda: engine
    yield TestClient(disabled_app)


class TestLabModeDisabled:
    def test_lab_routes_are_hidden(self, lab_disabled_client: TestClient) -> None:
        assert lab_disabled_client.get(f"{LAB}/config").status_code == 404
        assert lab_disabled_client.get(f"{LAB}/access-matrix").status_code == 404

    def test_ui_is_not_served(self, lab_disabled_client: TestClient) -> None:
        assert lab_disabled_client.get("/ui/", follow_redirects=False).status_code == 404

    def test_core_api_still_works(self, lab_disabled_client: TestClient) -> None:
        assert lab_disabled_client.get("/health").json()["lab_mode"] is False


class TestReset:
    def test_only_admin_can_reset(self) -> None:
        assert client.post(f"{LAB}/reset", headers=as_roles("engineer")).status_code == 403
        resp = client.post(f"{LAB}/reset", headers=as_roles("admin"))
        assert resp.status_code == 200
        assert {"removed_documents", "restored_chunks"} <= resp.json().keys()
