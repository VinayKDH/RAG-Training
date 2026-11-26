"""Interactive chunking preview: run any strategy on any text and inspect the result."""

from dataclasses import dataclass

from enterprise_rag.constants import (
    CHUNKER_FIXED,
    CHUNKER_PARENT_CHILD,
    CHUNKER_SEMANTIC,
    CHUNKER_STRUCTURE,
    LAB_PREVIEW_CHUNK_SIZE_DEFAULT,
    LAB_PREVIEW_OVERLAP_DEFAULT,
    TABLE_ROW_PREFIX,
    TABLE_SEPARATOR_MARKER,
)
from enterprise_rag.domain.models import AccessControlPolicy, Chunk, Document
from enterprise_rag.domain.protocols import ChunkingStrategy, Embedder
from enterprise_rag.ingestion.chunkers import (
    FixedTokenChunker,
    MarkdownStructureChunker,
    ParentChildChunker,
    SemanticBreakpointChunker,
)

PREVIEW_DOC_ID = "lab_preview"
PREVIEW_TITLE = "Lab preview document"


@dataclass(frozen=True)
class ChunkView:
    index: int
    section_path: str
    content: str
    token_count: int
    has_parent: bool
    parent_chunk_id: str | None
    parent_token_count: int | None
    contextual_prefix: str
    orphaned_table_rows: bool


@dataclass(frozen=True)
class ChunkingPreview:
    chunker_id: str
    chunk_count: int
    mean_tokens: float
    max_tokens: int
    orphaned_table_chunks: int
    chunks: list[ChunkView]


class UnknownChunkerError(ValueError):
    """Raised when the requested chunker id is not part of the lab catalog."""


def _has_orphaned_table_rows(content: str) -> bool:
    """True when a chunk holds table rows but lost the header/separator that explains them."""
    has_rows = any(line.strip().startswith(TABLE_ROW_PREFIX) for line in content.splitlines())
    return has_rows and TABLE_SEPARATOR_MARKER not in content


class ChunkingExplorer:
    def __init__(self, embedder: Embedder) -> None:
        self._embedder = embedder

    def _build(self, chunker_id: str, chunk_size: int, overlap: int) -> ChunkingStrategy:
        if chunker_id == CHUNKER_FIXED:
            return FixedTokenChunker(chunk_size=chunk_size, chunk_overlap=min(overlap, chunk_size - 1))
        if chunker_id == CHUNKER_STRUCTURE:
            return MarkdownStructureChunker(max_tokens=chunk_size)
        if chunker_id == CHUNKER_SEMANTIC:
            return SemanticBreakpointChunker(self._embedder)
        if chunker_id == CHUNKER_PARENT_CHILD:
            return ParentChildChunker(
                parent_tokens=chunk_size * 3,
                child_tokens=chunk_size,
                child_overlap=min(overlap, chunk_size - 1),
            )
        raise UnknownChunkerError(f"Unknown chunker '{chunker_id}'")

    def preview(
        self,
        text: str,
        chunker_id: str,
        chunk_size: int = LAB_PREVIEW_CHUNK_SIZE_DEFAULT,
        overlap: int = LAB_PREVIEW_OVERLAP_DEFAULT,
    ) -> ChunkingPreview:
        document = Document(
            doc_id=PREVIEW_DOC_ID,
            title=PREVIEW_TITLE,
            content=text,
            acl=AccessControlPolicy(),
        )
        chunks = self._build(chunker_id, chunk_size, overlap).chunk_document(document)
        views = [self._to_view(i, c) for i, c in enumerate(chunks)]
        sizes = [v.token_count for v in views]
        return ChunkingPreview(
            chunker_id=chunker_id,
            chunk_count=len(views),
            mean_tokens=round(sum(sizes) / len(sizes), 1) if sizes else 0.0,
            max_tokens=max(sizes, default=0),
            orphaned_table_chunks=sum(1 for v in views if v.orphaned_table_rows),
            chunks=views,
        )

    @staticmethod
    def _to_view(index: int, chunk: Chunk) -> ChunkView:
        prefix_end = chunk.contextualized_content.find(chunk.content)
        prefix = chunk.contextualized_content[:prefix_end].strip() if prefix_end > 0 else ""
        return ChunkView(
            index=index,
            section_path=chunk.section_path,
            content=chunk.content,
            token_count=len(chunk.content.split()),
            has_parent=chunk.parent_content is not None,
            parent_chunk_id=chunk.parent_chunk_id,
            parent_token_count=len(chunk.parent_content.split()) if chunk.parent_content else None,
            contextual_prefix=prefix,
            orphaned_table_rows=_has_orphaned_table_rows(chunk.content),
        )
