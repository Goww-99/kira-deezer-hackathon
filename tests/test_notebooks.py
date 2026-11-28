"""Notebooks stay thin: valid JSON, and project imports only from pipelines / config / logging_utils."""

import ast
import json
from pathlib import Path

import pytest

NOTEBOOKS = sorted((Path(__file__).resolve().parents[1] / "notebooks").glob("*.ipynb"))
ALLOWED = {"pipelines", "config", "logging_utils"}


@pytest.mark.parametrize("path", NOTEBOOKS, ids=lambda p: p.name)
def test_notebook_only_calls_pipelines(path: Path) -> None:
    nb = json.loads(path.read_text(encoding="utf-8"))
    assert nb["nbformat"] == 4
    for cell in nb["cells"]:
        if cell["cell_type"] != "code":
            continue
        tree = ast.parse("".join(cell["source"]))
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom) and node.module and node.module.startswith("deezer_apc."):
                assert node.module.split(".")[1] in ALLOWED, f"{path.name} imports {node.module}"
            if isinstance(node, ast.FunctionDef | ast.ClassDef):
                pytest.fail(f"{path.name} defines {node.name}: put logic in the package")
