"""Enforce HANDOVER §4.2 automatically.

Layers: domain <- data, evaluation, validation <- candidates, features, ranking, sequence, submission
<- pipelines <- cli. A module may import only from strictly lower layers (or its own package).
``config`` and ``logging_utils`` are shared utilities importable from every layer except ``domain``.
"""

from __future__ import annotations

import ast
from pathlib import Path

import pytest

SRC = Path(__file__).resolve().parents[1] / "src" / "deezer_apc"

LAYER = {
    "domain": 0,
    "data": 1,
    "evaluation": 1,
    "validation": 1,
    "candidates": 2,
    "features": 2,
    "ranking": 2,
    "sequence": 2,
    "submission": 2,
    "pipelines": 3,
    "cli": 4,
    "__main__": 5,
}
UTILITIES = {"config", "logging_utils"}

# Modules allowed to touch files / databases (HANDOVER §4.2) -- plus the CLI, which only prints.
IO_ALLOWED_PACKAGES = {"data", "submission"}
IO_ALLOWED_MODULES = {"evaluation/reports.py", "sequence/sasrec.py", "config.py", "cli.py"}
IO_MODULES = {"duckdb", "pyarrow", "pyarrow.parquet", "csv", "pickle", "shutil"}

MODULES = sorted(p for p in SRC.rglob("*.py"))


def _package(path: Path) -> str:
    rel = path.relative_to(SRC)
    return rel.parts[0] if len(rel.parts) > 1 else rel.stem


def _project_imports(path: Path) -> list[str]:
    tree = ast.parse(path.read_text(encoding="utf-8"))
    found = []
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.module and node.module.startswith("deezer_apc."):
            found.append(node.module.split(".")[1])
        elif isinstance(node, ast.Import):
            found += [a.name.split(".")[1] for a in node.names if a.name.startswith("deezer_apc.")]
    return found


def _all_imports(path: Path) -> set[str]:
    tree = ast.parse(path.read_text(encoding="utf-8"))
    names: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            names |= {a.name for a in node.names}
        elif isinstance(node, ast.ImportFrom) and node.module and node.level == 0:
            names.add(node.module)
    return names


@pytest.mark.parametrize("path", MODULES, ids=lambda p: str(p.relative_to(SRC)))
def test_dependency_rule(path: Path) -> None:
    pkg = _package(path)
    if pkg in UTILITIES or pkg == "__init__":
        assert not set(_project_imports(path)) - UTILITIES, f"{pkg} must stay dependency-free"
        return
    level = LAYER[pkg]
    for target in _project_imports(path):
        if target == pkg:
            continue
        if target in UTILITIES:
            assert pkg != "domain", "domain/ must not import anything from the project"
            continue
        assert LAYER[target] < level, f"{pkg} (layer {level}) imports {target} (layer {LAYER[target]})"


@pytest.mark.parametrize("path", MODULES, ids=lambda p: str(p.relative_to(SRC)))
def test_io_only_in_allowed_modules(path: Path) -> None:
    rel = path.relative_to(SRC).as_posix()
    if _package(path) in IO_ALLOWED_PACKAGES or rel in IO_ALLOWED_MODULES:
        return
    assert not _all_imports(path) & IO_MODULES, f"{rel} imports I/O modules"
    assert "open(" not in path.read_text(encoding="utf-8"), f"{rel} opens files"
