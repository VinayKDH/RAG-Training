"""End-to-end Integration Tests for the Capstone FastAPI RAG Service."""

from fastapi.testclient import TestClient

from apps.api.main import app
from enterprise_rag.constants import (
    HEADER_TENANT_ID,
    HEADER_USER_ROLES,
    ROUTE_EVALUATE,
    ROUTE_HEALTH,
    ROUTE_METRICS,
    ROUTE_QUERY,
    ROUTE_QUERY_STREAM,
)

client = TestClient(app)


def test_health_and_metrics_endpoints() -> None:
    health = client.get(ROUTE_HEALTH)
    assert health.status_code == 200
    assert health.json()["status"] == "healthy"
    assert health.json()["indexed_chunks"] > 0

    metrics = client.get(ROUTE_METRICS)
    assert metrics.status_code == 200
    assert "telemetry" in metrics.json()


def test_rbac_query_and_sse_streaming_endpoints() -> None:
    headers = {HEADER_TENANT_ID: "acme_corp", HEADER_USER_ROLES: "sre"}
    payload = {"question": "What exact CLI command drains a Raft leader during ERR_SHARD_QUORUM_429?"}

    resp = client.post(ROUTE_QUERY, json=payload, headers=headers)
    assert resp.status_code == 200
    body = resp.json()
    assert "--drain-timeout=45s" in body["answer"]
    assert len(body["citations"]) >= 1

    with client.stream("POST", ROUTE_QUERY_STREAM, json=payload, headers=headers) as stream_resp:
        assert stream_resp.status_code == 200
        raw_sse = "".join(stream_resp.iter_text())
        assert "event: citations" in raw_sse
        assert "event: token" in raw_sse
        assert "event: done" in raw_sse


def test_golden_evaluation_endpoint() -> None:
    eval_resp = client.post(ROUTE_EVALUATE)
    assert eval_resp.status_code == 200
    data = eval_resp.json()
    assert data["cases_evaluated"] == 5
    assert data["mean_recall_at_k"] == 1.0
