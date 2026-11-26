"""Learner-lab services powering the interactive UI (kept free of HTTP concerns)."""

from enterprise_rag.lab.access_matrix import AccessMatrixRow, build_access_matrix
from enterprise_rag.lab.chunking_explorer import ChunkingExplorer, UnknownChunkerError
from enterprise_rag.lab.personas import Persona, default_persona_id, list_personas
from enterprise_rag.lab.reporting import ablation_table, format_table
from enterprise_rag.lab.reset import ResetSummary, reset_to_reference_corpus
from enterprise_rag.lab.retrieval_compare import RetrievalComparator

__all__ = [
    "AccessMatrixRow",
    "ChunkingExplorer",
    "Persona",
    "ResetSummary",
    "RetrievalComparator",
    "UnknownChunkerError",
    "ablation_table",
    "build_access_matrix",
    "default_persona_id",
    "format_table",
    "list_personas",
    "reset_to_reference_corpus",
]
