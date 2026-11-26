"""Factory for the fresh handbook engines the advanced labs experiment on."""

from enterprise_rag.domain.protocols import ChunkingStrategy
from enterprise_rag.engine import EnterpriseRAGOrchestrator
from enterprise_rag.ingestion import load_handbook_corpus, load_security_lab_corpus
from enterprise_rag.lab.simulated_models import InstructionFollowingMockLLM


def build_engine(
    chunker: ChunkingStrategy | None = None,
    *,
    with_poisoned_document: bool = False,
    shield_enabled: bool = True,
    vulnerable_model: bool = False,
) -> EnterpriseRAGOrchestrator:
    """A fresh engine over the handbook corpus, optionally with the security-lab attack set up."""
    engine = EnterpriseRAGOrchestrator(chunker=chunker)
    engine.settings.context_shield_enabled = shield_enabled
    if vulnerable_model:
        engine.llm = InstructionFollowingMockLLM()
    documents = load_handbook_corpus()
    if with_poisoned_document:
        documents = documents + load_security_lab_corpus()
    engine.ingest(documents)
    return engine
