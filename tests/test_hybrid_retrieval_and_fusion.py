"""Tests for Hybrid Search, Okapi BM25, RRF, Query Transforms, Reranking, & MMR."""

from enterprise_rag.domain import UserPrincipal
from enterprise_rag.indexing import InMemoryVectorStore, OkapiBM25Index
from enterprise_rag.ingestion import IngestionPipeline, ParentChildChunker, load_enterprise_corpus
from enterprise_rag.providers import CitationAwareMockLLM, DeterministicSemanticEmbedder
from enterprise_rag.retrieval import (
    HybridRetriever,
    QueryTransformer,
    convex_score_fusion,
    reciprocal_rank_fusion,
)


def test_hybrid_retrieval_excels_on_exact_error_codes_and_cli_flags() -> None:
    embedder = DeterministicSemanticEmbedder()
    vstore = InMemoryVectorStore()
    bm25 = OkapiBM25Index()
    IngestionPipeline(ParentChildChunker(), embedder, vstore, bm25).ingest_documents(
        load_enterprise_corpus()
    )

    sre = UserPrincipal(principal_id="sre1", tenant_id="acme_corp", roles=frozenset({"sre"}))
    retriever = HybridRetriever(embedder, vstore, bm25)

    hits = retriever.retrieve(
        queries=["What CLI command mitigates ERR_SHARD_QUORUM_429 leader drain?"],
        principal=sre,
        top_k_final=3,
    )
    assert hits
    assert hits[0].chunk.doc_id == "doc_sre_002"
    assert any("--drain-timeout=45s" in h.chunk.generation_text for h in hits)


def test_fusion_and_query_transformations() -> None:
    embedder = DeterministicSemanticEmbedder()
    llm = CitationAwareMockLLM()
    vstore = InMemoryVectorStore()
    bm25 = OkapiBM25Index()
    IngestionPipeline(ParentChildChunker(), embedder, vstore, bm25).ingest_documents(
        load_enterprise_corpus()
    )

    pub = UserPrincipal(principal_id="u1", tenant_id="acme_corp", roles=frozenset({"public"}))
    q = "Enterprise Scale Sustained RPS limit"
    d_hits = vstore.search(embedder.embed_query(q), pub, top_k=5)
    s_hits = bm25.search(q, pub, top_k=5)

    rrf = reciprocal_rank_fusion([d_hits, s_hits], top_k=3)
    cvx = convex_score_fusion(d_hits, s_hits, top_k=3)
    assert rrf[0].chunk.doc_id == "doc_api_003"
    assert cvx[0].chunk.doc_id == "doc_api_003"

    transformer = QueryTransformer(llm)
    assert len(transformer.expand_multi_query(q)) >= 2
    assert len(transformer.generate_hyde_passage(q)) > 20
    assert len(transformer.generate_step_back_query(q)) > 15
