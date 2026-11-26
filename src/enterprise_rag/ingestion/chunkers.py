"""Production Chunking Strategies: Fixed, Structure/Table-Aware, Semantic, & Parent-Child."""

import hashlib
import re

import numpy as np

from enterprise_rag.constants import (
    CONTEXTUAL_CHUNK_PREFIX_TEMPLATE,
    DEFAULT_CHILD_CHUNK_TOKENS,
    DEFAULT_CHILD_OVERLAP_TOKENS,
    DEFAULT_CHUNK_OVERLAP_TOKENS,
    DEFAULT_CHUNK_SIZE_TOKENS,
    DEFAULT_PARENT_CHUNK_TOKENS,
    MIN_CHUNK_CHAR_LENGTH,
    SEMANTIC_BREAKPOINT_PERCENTILE,
)
from enterprise_rag.domain.models import Chunk, Document
from enterprise_rag.domain.protocols import Embedder


def _make_chunk_id(doc_id: str, index: int, text: str) -> str:
    short_hash = hashlib.sha1(text.encode("utf-8")).hexdigest()[:8]
    return f"chunk_{doc_id}_{index:02d}_{short_hash}"


def _build_contextual_text(document: Document, section_path: str, content: str) -> str:
    prefix = CONTEXTUAL_CHUNK_PREFIX_TEMPLATE.format(
        title=document.title,
        section_path=section_path or "Root",
        classification=document.acl.classification,
    )
    return f"{prefix}{content}"


class FixedTokenChunker:
    """Baseline sliding-window whitespace token chunker (demonstrates Naive RAG pitfalls)."""

    def __init__(
        self,
        chunk_size: int = DEFAULT_CHUNK_SIZE_TOKENS,
        chunk_overlap: int = DEFAULT_CHUNK_OVERLAP_TOKENS,
    ) -> None:
        if chunk_overlap >= chunk_size:
            raise ValueError("chunk_overlap must be strictly smaller than chunk_size")
        self._chunk_size = chunk_size
        self._chunk_overlap = chunk_overlap

    def chunk_document(self, document: Document) -> list[Chunk]:
        words = document.content.split()
        step = self._chunk_size - self._chunk_overlap
        chunks: list[Chunk] = []
        chunk_idx = 0
        for start in range(0, max(1, len(words)), step):
            window = words[start : start + self._chunk_size]
            text = " ".join(window).strip()
            if len(text) < MIN_CHUNK_CHAR_LENGTH:
                continue
            cid = _make_chunk_id(document.doc_id, chunk_idx, text)
            chunks.append(
                Chunk(
                    chunk_id=cid,
                    doc_id=document.doc_id,
                    title=document.title,
                    content=text,
                    contextualized_content=_build_contextual_text(document, "FlatWindow", text),
                    section_path="FlatWindow",
                    acl=document.acl,
                    metadata=dict(document.metadata),
                )
            )
            chunk_idx += 1
            if start + self._chunk_size >= len(words):
                break
        return chunks


class MarkdownStructureChunker:
    """Header-hierarchy & Markdown-table preserving enterprise chunker + Contextual Retrieval.

    - Tracks H1 > H2 > H3 breadcrumb section paths.
    - Keeps Markdown tables intact or repeats table header + separator on row batches.
    - Prepends Anthropic-style Contextual Retrieval document/section headers to `contextualized_content`.
    """

    def __init__(self, max_tokens: int = DEFAULT_CHUNK_SIZE_TOKENS) -> None:
        self._max_tokens = max_tokens

    def chunk_document(self, document: Document) -> list[Chunk]:
        lines = document.content.splitlines()
        headers: dict[int, str] = {}
        sections: list[tuple[str, list[str]]] = []
        current_lines: list[str] = []
        current_path = document.title

        for line in lines:
            header_match = re.match(r"^(#{1,3})\s+(.+)$", line.strip())
            if header_match:
                if current_lines:
                    sections.append((current_path, current_lines))
                    current_lines = []
                level = len(header_match.group(1))
                headers[level] = header_match.group(2).strip()
                for deeper in [k for k in headers if k > level]:
                    del headers[deeper]
                current_path = " > ".join(headers[k] for k in sorted(headers))
            else:
                current_lines.append(line)

        if current_lines:
            sections.append((current_path, current_lines))

        chunks: list[Chunk] = []
        idx = 0
        for section_path, sec_lines in sections:
            blocks = self._split_section_preserving_tables(sec_lines)
            for block in blocks:
                cleaned = block.strip()
                if len(cleaned) < MIN_CHUNK_CHAR_LENGTH:
                    continue
                cid = _make_chunk_id(document.doc_id, idx, cleaned)
                chunks.append(
                    Chunk(
                        chunk_id=cid,
                        doc_id=document.doc_id,
                        title=document.title,
                        content=cleaned,
                        contextualized_content=_build_contextual_text(
                            document, section_path, cleaned
                        ),
                        section_path=section_path,
                        acl=document.acl,
                        metadata=dict(document.metadata),
                    )
                )
                idx += 1
        return chunks

    def _split_section_preserving_tables(self, lines: list[str]) -> list[str]:
        blocks: list[str] = []
        prose_buffer: list[str] = []
        table_buffer: list[str] = []

        def flush_prose() -> None:
            nonlocal prose_buffer
            text = "\n".join(prose_buffer).strip()
            prose_buffer = []
            if not text:
                return
            words = text.split()
            if len(words) <= self._max_tokens:
                blocks.append(text)
            else:
                for start in range(0, len(words), self._max_tokens):
                    blocks.append(" ".join(words[start : start + self._max_tokens]))

        def flush_table() -> None:
            nonlocal table_buffer
            if not table_buffer:
                return
            if len(table_buffer) <= 3:
                blocks.append("\n".join(table_buffer))
            else:
                header = table_buffer[:2]
                data_rows = table_buffer[2:]
                # Keep table rows grouped with header so every table chunk is self-contained
                batch: list[str] = []
                for row in data_rows:
                    candidate = "\n".join(header + batch + [row])
                    if len(candidate.split()) > self._max_tokens and batch:
                        blocks.append("\n".join(header + batch))
                        batch = [row]
                    else:
                        batch.append(row)
                if batch:
                    blocks.append("\n".join(header + batch))
            table_buffer = []

        for line in lines:
            if line.strip().startswith("|"):
                flush_prose()
                table_buffer.append(line.strip())
            else:
                flush_table()
                prose_buffer.append(line)

        flush_table()
        flush_prose()
        return blocks


class SemanticBreakpointChunker:
    """Embedding-similarity breakpoint chunker (splits where adjacent sentence cosine drops)."""

    def __init__(
        self,
        embedder: Embedder,
        breakpoint_percentile: float = SEMANTIC_BREAKPOINT_PERCENTILE,
    ) -> None:
        self._embedder = embedder
        self._percentile = breakpoint_percentile

    def chunk_document(self, document: Document) -> list[Chunk]:
        sentences = [
            s.strip()
            for s in re.split(r"(?<=[.!?])\s+|\n{2,}", document.content)
            if len(s.strip()) >= MIN_CHUNK_CHAR_LENGTH
        ]
        if not sentences:
            return []
        if len(sentences) == 1:
            cid = _make_chunk_id(document.doc_id, 0, sentences[0])
            return [
                Chunk(
                    chunk_id=cid,
                    doc_id=document.doc_id,
                    title=document.title,
                    content=sentences[0],
                    contextualized_content=_build_contextual_text(
                        document, "SemanticSegment", sentences[0]
                    ),
                    section_path="SemanticSegment",
                    acl=document.acl,
                    metadata=dict(document.metadata),
                )
            ]

        vectors = self._embedder.embed_documents(sentences)
        distances: list[float] = []
        for idx in range(len(sentences) - 1):
            sim = float(np.dot(vectors[idx], vectors[idx + 1]))
            distances.append(1.0 - sim)

        threshold = float(np.percentile(distances, self._percentile))
        groups: list[list[str]] = [[sentences[0]]]
        for idx, dist in enumerate(distances):
            if dist > threshold:
                groups.append([sentences[idx + 1]])
            else:
                groups[-1].append(sentences[idx + 1])

        chunks: list[Chunk] = []
        for group_idx, sent_group in enumerate(groups):
            merged = " ".join(sent_group)
            cid = _make_chunk_id(document.doc_id, group_idx, merged)
            chunks.append(
                Chunk(
                    chunk_id=cid,
                    doc_id=document.doc_id,
                    title=document.title,
                    content=merged,
                    contextualized_content=_build_contextual_text(
                        document, f"SemanticGroup-{group_idx}", merged
                    ),
                    section_path=f"SemanticGroup-{group_idx}",
                    acl=document.acl,
                    metadata=dict(document.metadata),
                )
            )
        return chunks


class ParentChildChunker:
    """Small-to-Big Chunker: indexes granular child chunks for embedding precision,
    while attaching full parent section context for LLM synthesis.
    """

    def __init__(
        self,
        parent_tokens: int = DEFAULT_PARENT_CHUNK_TOKENS,
        child_tokens: int = DEFAULT_CHILD_CHUNK_TOKENS,
        child_overlap: int = DEFAULT_CHILD_OVERLAP_TOKENS,
    ) -> None:
        self._parent_chunker = MarkdownStructureChunker(max_tokens=parent_tokens)
        self._child_tokens = child_tokens
        self._child_overlap = child_overlap

    def chunk_document(self, document: Document) -> list[Chunk]:
        parents = self._parent_chunker.chunk_document(document)
        children: list[Chunk] = []
        step = max(1, self._child_tokens - self._child_overlap)
        child_counter = 0

        for parent in parents:
            # Keep tables intact as a single child linked to parent
            if "|" in parent.content and "---" in parent.content:
                children.append(
                    Chunk(
                        chunk_id=parent.chunk_id,
                        doc_id=document.doc_id,
                        title=document.title,
                        content=parent.content,
                        contextualized_content=parent.contextualized_content,
                        section_path=parent.section_path,
                        acl=document.acl,
                        parent_chunk_id=parent.chunk_id,
                        parent_content=parent.content,
                        metadata=dict(document.metadata),
                    )
                )
                continue

            words = parent.content.split()
            for start in range(0, max(1, len(words)), step):
                sub_text = " ".join(words[start : start + self._child_tokens]).strip()
                if len(sub_text) < MIN_CHUNK_CHAR_LENGTH:
                    continue
                cid = _make_chunk_id(document.doc_id, child_counter, sub_text)
                children.append(
                    Chunk(
                        chunk_id=cid,
                        doc_id=document.doc_id,
                        title=document.title,
                        content=sub_text,
                        contextualized_content=_build_contextual_text(
                            document, parent.section_path, sub_text
                        ),
                        section_path=parent.section_path,
                        acl=document.acl,
                        parent_chunk_id=parent.chunk_id,
                        parent_content=parent.content,
                        metadata=dict(document.metadata),
                    )
                )
                child_counter += 1
                if start + self._child_tokens >= len(words):
                    break

        return children
