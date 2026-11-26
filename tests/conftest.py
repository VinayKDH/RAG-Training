"""Shared fixtures: the handbook corpus ingested once, and reusable principals."""

import re
from pathlib import Path

import pytest

from enterprise_rag import EnterpriseRAGOrchestrator, UserPrincipal
from enterprise_rag.constants import (
    HANDBOOK_CORPUS_RELATIVE_PATH,
    SECURITY_LAB_CORPUS_RELATIVE_PATH,
    resolve_repo_root,
)
from enterprise_rag.domain.models import Chunk
from enterprise_rag.ingestion import load_enterprise_corpus


def handbook_dir() -> Path:
    return resolve_repo_root() / HANDBOOK_CORPUS_RELATIVE_PATH


def security_lab_dir() -> Path:
    return resolve_repo_root() / SECURITY_LAB_CORPUS_RELATIVE_PATH


def make_principal(role: str, tenant: str = "acme_corp", name: str | None = None) -> UserPrincipal:
    return UserPrincipal(
        principal_id=name or f"test_{role}", tenant_id=tenant, roles=frozenset({role})
    )


@pytest.fixture(scope="session")
def handbook_engine() -> EnterpriseRAGOrchestrator:
    """Read-only shared engine. Tests that change engine state must build their own."""
    engine = EnterpriseRAGOrchestrator()
    engine.ingest(load_enterprise_corpus(handbook_dir()))
    return engine


@pytest.fixture(scope="session")
def handbook_chunks(handbook_engine: EnterpriseRAGOrchestrator) -> list[Chunk]:
    store = handbook_engine.vector_store
    return sorted(store._chunks_by_id.values(), key=lambda c: c.chunk_id)  # type: ignore[attr-defined]


@pytest.fixture(scope="session")
def handbook_sentence_vectors(handbook_engine: EnterpriseRAGOrchestrator):
    """Sentence-level vectors: a corpus large enough for compression trade-offs to be real."""
    sentences = [
        s.strip()
        for doc in load_enterprise_corpus(handbook_dir())
        for s in re.split(r"(?<=[.!?])\s+|\n", doc.content)
        if len(s.split()) >= 5
    ]
    return sentences, handbook_engine.embedder.embed_documents(sentences)


@pytest.fixture
def engineer() -> UserPrincipal:
    return make_principal("engineer")


@pytest.fixture
def employee() -> UserPrincipal:
    return make_principal("employee")


@pytest.fixture
def admin() -> UserPrincipal:
    return make_principal("admin")
