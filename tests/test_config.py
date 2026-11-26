"""Regression tests for configuration loading."""

from pathlib import Path

import pytest

from enterprise_rag.config import RAGSettings
from enterprise_rag.constants import ENV_FILE_NAME, resolve_repo_root


def test_env_file_is_anchored_to_repo_root_not_cwd() -> None:
    """Notebooks run with cwd=labs/, so `.env` must not be resolved relative to the cwd."""
    env_file = Path(str(RAGSettings.model_config["env_file"]))
    assert env_file.is_absolute()
    assert env_file == resolve_repo_root() / ENV_FILE_NAME


def test_rag_prefixed_env_vars_load_from_any_cwd(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Environment variables with the RAG_ prefix are honoured from any working directory."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("RAG_TOP_K_FINAL", "3")
    assert RAGSettings().top_k_final == 3
