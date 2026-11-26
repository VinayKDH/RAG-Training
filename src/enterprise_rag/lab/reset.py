"""Restore the sandbox to the reference corpus after learners experiment."""

from dataclasses import dataclass

from enterprise_rag.engine import EnterpriseRAGOrchestrator
from enterprise_rag.ingestion import load_enterprise_corpus


@dataclass(frozen=True)
class ResetSummary:
    removed_documents: int
    restored_chunks: int


def reset_to_reference_corpus(engine: EnterpriseRAGOrchestrator) -> ResetSummary:
    """Delete learner-added documents, then re-ingest the corpus (changed docs are replaced)."""
    reference = load_enterprise_corpus()
    reference_ids = {doc.doc_id for doc in reference}
    extras = [r.doc_id for r in engine.catalog.all_records() if r.doc_id not in reference_ids]
    for doc_id in extras:
        engine.delete_document(doc_id)
    restored = engine.ingest(reference)
    return ResetSummary(removed_documents=len(extras), restored_chunks=restored)
