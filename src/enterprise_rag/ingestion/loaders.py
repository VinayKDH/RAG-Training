"""Corpus loaders parsing YAML-style frontmatter and enterprise ACL metadata."""

import json
from pathlib import Path
from typing import Any

from enterprise_rag.constants import (
    CLASSIFICATION_PUBLIC,
    DEFAULT_CORPUS_RELATIVE_PATH,
    DEFAULT_ENCODING,
    DEFAULT_TENANT_ID,
    FRONTMATTER_DELIMITER,
    GOLDEN_DATASET_FILENAME,
    HANDBOOK_CORPUS_RELATIVE_PATH,
    MARKDOWN_GLOB_PATTERN,
    ROLE_PUBLIC,
    SECURITY_LAB_CORPUS_RELATIVE_PATH,
    resolve_repo_root,
)
from enterprise_rag.domain.models import AccessControlPolicy, Document


def parse_markdown_with_frontmatter(raw_text: str, fallback_id: str) -> Document:
    """Parse markdown document with `---` metadata frontmatter into a typed Document."""
    stripped = raw_text.strip()
    meta: dict[str, str] = {}
    body = stripped

    if stripped.startswith(FRONTMATTER_DELIMITER):
        parts = stripped.split(FRONTMATTER_DELIMITER, maxsplit=2)
        if len(parts) == 3:
            header_lines = parts[1].strip().splitlines()
            body = parts[2].strip()
            for line in header_lines:
                if ":" in line:
                    key, val = line.split(":", maxsplit=1)
                    meta[key.strip()] = val.strip()

    doc_id = meta.pop("doc_id", fallback_id)
    title = meta.pop("title", fallback_id)
    tenant_id = meta.pop("tenant_id", DEFAULT_TENANT_ID)
    classification = meta.pop("classification", CLASSIFICATION_PUBLIC)
    raw_roles = meta.pop("allowed_roles", ROLE_PUBLIC)
    roles = frozenset(r.strip() for r in raw_roles.split(",") if r.strip())

    acl = AccessControlPolicy(
        tenant_id=tenant_id,
        classification=classification,
        allowed_roles=roles,
    )
    return Document(
        doc_id=doc_id,
        title=title,
        content=body,
        acl=acl,
        metadata=meta,
    )


def load_enterprise_corpus(corpus_dir: Path | None = None) -> list[Document]:
    """Load all markdown documents from the enterprise corpus directory."""
    target_dir = corpus_dir or (resolve_repo_root() / DEFAULT_CORPUS_RELATIVE_PATH)
    documents: list[Document] = []
    for file_path in sorted(target_dir.glob(MARKDOWN_GLOB_PATTERN)):
        raw = file_path.read_text(encoding=DEFAULT_ENCODING)
        documents.append(parse_markdown_with_frontmatter(raw, fallback_id=file_path.stem))
    return documents


def load_golden_eval_dataset(corpus_dir: Path | None = None) -> list[dict[str, Any]]:
    """Load golden evaluation benchmark cases."""
    target_dir = corpus_dir or (resolve_repo_root() / DEFAULT_CORPUS_RELATIVE_PATH)
    dataset_path = target_dir / GOLDEN_DATASET_FILENAME
    return json.loads(dataset_path.read_text(encoding=DEFAULT_ENCODING))


def handbook_corpus_dir() -> Path:
    """Directory of the advanced-labs corpus (handbook, service catalog, versioned policies)."""
    return resolve_repo_root() / HANDBOOK_CORPUS_RELATIVE_PATH


def load_handbook_corpus() -> list[Document]:
    return load_enterprise_corpus(handbook_corpus_dir())


def load_handbook_golden() -> list[dict[str, Any]]:
    return load_golden_eval_dataset(handbook_corpus_dir())


def load_security_lab_corpus() -> list[Document]:
    """Deliberately poisoned documents for the injection lab. Never load into production."""
    return load_enterprise_corpus(resolve_repo_root() / SECURITY_LAB_CORPUS_RELATIVE_PATH)
