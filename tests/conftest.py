"""Shared fixtures: a tiny synthetic dataset with the real raw-file schema, and a matching config preset."""

from __future__ import annotations

import shutil
from pathlib import Path

import pytest
import yaml

from tests.synthetic import SyntheticDataset, write_synthetic_dataset

REPO_ROOT = Path(__file__).resolve().parents[1]
CONFIG_DIR = REPO_ROOT / "configs"


@pytest.fixture(scope="session")
def synthetic_data(tmp_path_factory: pytest.TempPathFactory) -> SyntheticDataset:
    """Raw parquet files written once per test session under a temporary ``raw/`` folder."""
    root = tmp_path_factory.mktemp("synthetic")
    return write_synthetic_dataset(root / "raw", seed=0)


@pytest.fixture()
def synthetic_config(synthetic_data: SyntheticDataset, tmp_path: Path) -> Path:
    """A preset pointing at the synthetic data, with small sizes, next to a copy of ``base.yaml``."""
    shutil.copy(CONFIG_DIR / "base.yaml", tmp_path / "base.yaml")
    preset = {
        "data": {
            "raw_dir": str(synthetic_data.raw_dir),
            "cache_dir": str(tmp_path / "cache"),
            "use_audio": True,
        },
        "validation": {"n_val": 200},
        "candidates": {"n_cand": 30, "ease_top": 300, "emb_top": 600, "title_model": None},
        "ranking": {"max_neg": 20, "use_catboost": False},
        "sequence": {"device": "cpu", "epochs": 1, "dim": 16},
        "output": {
            "dir": str(tmp_path / "outputs"),
            "submissions_dir": str(tmp_path / "outputs" / "submissions"),
            "experiments_csv": str(tmp_path / "outputs" / "experiments.csv"),
        },
    }
    path = tmp_path / "synthetic.yaml"
    path.write_text(yaml.safe_dump(preset), encoding="utf-8")
    return path
