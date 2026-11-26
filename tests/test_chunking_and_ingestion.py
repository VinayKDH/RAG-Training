"""Tests for Chunking Strategies, Table Header Preservation, & Idempotent Ingestion."""

from enterprise_rag.domain import AccessControlPolicy, Document
from enterprise_rag.indexing import InMemoryVectorStore, OkapiBM25Index
from enterprise_rag.ingestion import (
    FixedTokenChunker,
    IngestionPipeline,
    MarkdownStructureChunker,
    ParentChildChunker,
    SemanticBreakpointChunker,
    load_enterprise_corpus,
)
from enterprise_rag.providers import DeterministicSemanticEmbedder


def test_markdown_and_parent_child_preserve_table_headers() -> None:
    corpus = load_enterprise_corpus()
    api_doc = next(d for d in corpus if d.doc_id == "doc_api_003")

    md_chunks = MarkdownStructureChunker(max_tokens=55).chunk_document(api_doc)
    table_chunks = [c for c in md_chunks if "Enterprise Scale" in c.content]
    assert table_chunks
    assert all("Plan Tier" in c.content for c in table_chunks)

    pc_chunks = ParentChildChunker(parent_tokens=300, child_tokens=50, child_overlap=10).chunk_document(
        api_doc
    )
    assert pc_chunks
    assert all(len(c.generation_text) >= len(c.content) for c in pc_chunks)


def test_semantic_and_fixed_chunkers_produce_contextual_chunks() -> None:
    embedder = DeterministicSemanticEmbedder()
    corpus = load_enterprise_corpus()
    arch_doc = next(d for d in corpus if d.doc_id == "doc_arch_001")

    fixed = FixedTokenChunker(chunk_size=60, chunk_overlap=12).chunk_document(arch_doc)
    semantic = SemanticBreakpointChunker(embedder=embedder).chunk_document(arch_doc)
    assert len(fixed) >= 2
    assert len(semantic) >= 2
    assert fixed[0].contextualized_content.startswith("[Document:")


def test_ingestion_idempotency_and_pii_redaction() -> None:
    embedder = DeterministicSemanticEmbedder()
    vstore = InMemoryVectorStore()
    bm25 = OkapiBM25Index()
    pipeline = IngestionPipeline(ParentChildChunker(), embedder, vstore, bm25)

    doc = Document(
        doc_id="doc_pii_test",
        title="PII Incident Log",
        content="User alice@example.com leaked SSN 999-11-2222 and key sk-1234567890abcdefghij during test.",
        acl=AccessControlPolicy(),
    )
    first = pipeline.ingest_documents([doc])
    second = pipeline.ingest_documents([doc])
    assert len(first) >= 1
    assert len(second) == 0
    assert "[REDACTED_EMAIL]" in first[0].content
    assert "[REDACTED_SSN]" in first[0].content
    assert "[REDACTED_SECRET]" in first[0].content
