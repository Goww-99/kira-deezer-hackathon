"""End-to-end runs on the synthetic fixture (same commands the run machine uses on real data)."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from deezer_apc.cli import main
from deezer_apc.config import load_settings
from deezer_apc.data.loader import load_dataset
from deezer_apc.pipelines.common import SplitMismatchError, get_split, training_without
from deezer_apc.pipelines.level1_baseline import run_level1


def test_level1_end_to_end(synthetic_config) -> None:
    settings = load_settings(synthetic_config)
    result = run_level1(settings)
    assert result.submission.path.exists()
    assert result.submission.rows == 50 * 39
    assert result.val_popularity is not None
    assert result.val_blend.score > result.val_popularity.score + 0.1  # baseline must beat popularity
    assert (
        result.val_blend.per_scenario.loc["title_only", "score"]
        > result.val_popularity.per_scenario.loc["title_only", "score"]
    )
    assert (result.candidate_recall["POOL"] > 0.5).all()
    log = pd.read_csv(settings.output.experiments_csv, dtype=str)
    assert log.iloc[-1]["level"] == "1" and log.iloc[-1]["split_id"] == result.split_id
    assert {f"score_{s}" for s in ("title_only", "title_10", "title_25rand")} <= set(log.columns)
    for needle in ("Candidate recall", "popularity", "level 1 blend", "submission:"):
        assert needle in result.text


def test_split_is_frozen_and_checked(synthetic_config) -> None:
    settings = load_settings(synthetic_config)
    dataset = load_dataset(settings)
    first = get_split(settings, dataset)
    again = get_split(settings, dataset)
    assert first.created and not again.created and first.split_id == again.split_id
    rest = training_without(dataset, first.split)
    assert not set(rest.ids) & set(first.split.queries.ids)  # no leakage
    with pytest.raises(SplitMismatchError):
        get_split(load_settings(synthetic_config, ["validation.n_val=150"]), dataset)


def test_cli_full_level1_flow(synthetic_config) -> None:
    cfg = str(synthetic_config)
    assert main(["build-split", "--config", cfg]) == 0
    assert main(["run", "--level", "1", "--config", cfg]) == 0
    out_dir = Path(load_settings(synthetic_config).output.submissions_dir)
    submission = sorted(out_dir.glob("submission_1_*.csv"))[-1]
    assert main(["check-submission", str(submission), "--config", cfg]) == 0
    bad = out_dir / "bad.csv"
    pd.read_csv(submission, dtype=str).iloc[1:].to_csv(bad, index=False)
    assert main(["check-submission", str(bad), "--config", cfg]) == 1
    assert (
        main(["build-split", "--config", cfg, "--set", "validation.n_val=150"]) == 1
    )  # frozen split guarded
    assert np.isfinite(pd.read_csv(load_settings(synthetic_config).output.experiments_csv)["score"]).all()
