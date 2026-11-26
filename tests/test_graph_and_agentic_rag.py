"""Tests for EnterpriseGraphRAG Personalized PageRank & Corrective RAG (CRAG) Loop."""

from enterprise_rag import EnterpriseRAGOrchestrator, UserPrincipal
from enterprise_rag.constants import CRAG_STATUS_ABSTAINED
from enterprise_rag.ingestion import load_enterprise_corpus


def test_graph_rag_multi_hop_and_crag_safe_abstention() -> None:
    orchestrator = EnterpriseRAGOrchestrator()
    orchestrator.ingest(load_enterprise_corpus())

    engineer = UserPrincipal(
        principal_id="eng_test",
        tenant_id="acme_corp",
        roles=frozenset({"engineer"}),
    )
    resp = orchestrator.query(
        "Which team owns BillingGateway, what Kafka cluster does it depend on, and which PagerDuty policy handles escalations?",
        principal=engineer,
        use_cache=False,
    )
    assert "CorePayments" in resp.answer
    assert "ledger-events" in resp.answer
    assert "PD-FIN-01" in resp.answer
    assert resp.graph_entities

    abstain = orchestrator.query(
        "Recipe for sourdough brioche fermentation at high altitude",
        principal=engineer,
        use_cache=False,
    )
    assert abstain.crag_status == CRAG_STATUS_ABSTAINED
    assert abstain.answer.startswith("INSUFFICIENT_CONTEXT")
