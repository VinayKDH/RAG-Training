"""Automated Execution Test verifying all 6 Jupyter Lab Notebooks run cleanly end-to-end."""

from pathlib import Path

import nbclient
import nbformat
import pytest

from enterprise_rag.constants import resolve_repo_root

LAB_NOTEBOOKS = sorted((resolve_repo_root() / "labs").glob("lab_*.ipynb"))


@pytest.mark.parametrize("notebook_path", LAB_NOTEBOOKS, ids=lambda p: p.name)
def test_execute_jupyter_lab_notebook(notebook_path: Path) -> None:
    nb = nbformat.read(notebook_path, as_version=4)
    client = nbclient.NotebookClient(
        nb,
        timeout=60,
        kernel_name="python3",
        resources={"metadata": {"path": str(notebook_path.parent)}},
    )
    client.execute()
