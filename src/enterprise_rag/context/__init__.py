"""Context engineering: deciding exactly which evidence reaches the model, and checking its use."""

from enterprise_rag.context.attribution import (
    AttributionReport,
    CitationVerifier,
    SentenceAttribution,
    split_cited_sentences,
)
from enterprise_rag.context.engineering import (
    CompressionOutcome,
    ExtractiveCompressor,
    estimate_tokens,
    reorder_for_attention,
    truncate_to_budget,
)

__all__ = [
    "AttributionReport",
    "CitationVerifier",
    "CompressionOutcome",
    "ExtractiveCompressor",
    "SentenceAttribution",
    "estimate_tokens",
    "reorder_for_attention",
    "split_cited_sentences",
    "truncate_to_budget",
]
