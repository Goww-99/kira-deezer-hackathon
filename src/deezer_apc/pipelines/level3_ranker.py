"""Level 3 learned ranker on the level-2 candidate pools -> ``submission_3``.

Steps:
1. Load the dataset, the frozen split and the level-2 artefacts (``<cache_dir>/<profile>/level2/``); the pools
   must come from the same split.
2. Add ranker features (validation pool with training popularity *without* validation playlists, test pool
   with all training playlists, mirroring how the generators were fitted).
3. Train LightGBM LambdaRank (+ CatBoost YetiRank) on sampled Val-A rows, early-stopping on a held-out
   slice of Val-A playlists (``ranking.stop_fraction``), so Val-B stays an honest measurement.
4. Compare on Val-B (final filled top-50 lists): level-2 blend, LightGBM, CatBoost, rank average. Keep the
   best, log it, predict the test pool, write and validate ``submission_3_<timestamp>.csv``.

Artefacts (``<cache_dir>/<profile>/level3/``): ``lgbm.txt`` (LightGBM model), ``features.json`` (feature
list), ``importance.json`` (LightGBM gain shares).
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

import numpy as np
import pandas as pd

from deezer_apc.candidates.blend import top_items
from deezer_apc.config import Settings
from deezer_apc.data import cache
from deezer_apc.data.loader import load_dataset
from deezer_apc.domain.types import BLEND, N_RECOMMENDATIONS, PART, PLAYLIST_ID, Playlists, ValidationSplit
from deezer_apc.evaluation.metrics import ScoreReport, evaluate_predictions
from deezer_apc.evaluation.reports import compare_reports, format_report, log_experiment
from deezer_apc.features.ranker_features import add_features, feature_columns
from deezer_apc.logging_utils import get_logger, timed
from deezer_apc.pipelines.common import fill_order, format_split_table, get_split, training_without
from deezer_apc.ranking import catboost_ranker, lgbm
from deezer_apc.ranking.ensemble import rank_average
from deezer_apc.ranking.sampling import sample_training_rows
from deezer_apc.submission.writer import SubmissionCheck, fill_predictions, write_submission

log = get_logger(__name__)
LEVEL, EXPERIMENT = 3, "3_ranker"
SOURCE_LEVEL = 2
BLEND_LABEL, LGBM_LABEL, CAT_LABEL, AVG_LABEL = "level 2 blend", "LightGBM", "CatBoost", "LightGBM + CatBoost"
SCORE_COLUMNS = {BLEND_LABEL: BLEND, LGBM_LABEL: "p_lgbm", CAT_LABEL: "p_cat", AVG_LABEL: "p_avg"}


class MissingPoolsError(RuntimeError):
    """Level-2 pools are missing or were built on another validation split."""


class ExtraFeatures(Protocol):
    """Optional extra feature source for a ranker level (e.g. SASRec scores at level 4)."""

    def prepare(self, settings: Settings, dataset, split: ValidationSplit) -> list[str]:
        """Fit what is needed; return report lines (e.g. a sanity check)."""

    def add(self, frame: pd.DataFrame, queries: Playlists, split_kind: str) -> None:
        """Add feature columns in place; ``split_kind`` is ``"val"`` or ``"test"``."""


@dataclass(frozen=True)
class Level3Result:
    """Everything a notebook or the CLI needs to display."""

    reports: dict[str, ScoreReport]
    chosen: str
    importance: pd.Series
    submission: SubmissionCheck
    split_id: str
    text: str

    @property
    def val_best(self) -> ScoreReport:
        """Val-B report of the model used for the submission."""
        return self.reports[self.chosen]


def run_level3(settings: Settings) -> Level3Result:
    """Run level 3 end to end (needs ``run --level 2`` first, same profile and split)."""
    return run_ranker(settings, LEVEL, EXPERIMENT)


def run_ranker(
    settings: Settings, level: int, experiment: str, extra: ExtraFeatures | None = None
) -> Level3Result:
    """Ranker on the level-2 pools, optionally with extra features; writes ``submission_<level>``."""
    with timed(log, "load dataset"):
        dataset = load_dataset(settings)
    frozen = get_split(settings, dataset)
    source = settings.cache_dir / f"level{SOURCE_LEVEL}"
    generators = _check_pools(source, frozen.split_id)
    extra_lines = extra.prepare(settings, dataset, frozen.split) if extra is not None else []
    pop_val = np.bincount(training_without(dataset, frozen.split).items, minlength=dataset.catalog.n_items)
    pop_full = np.bincount(dataset.train.items, minlength=dataset.catalog.n_items)
    resources = (dataset.catalog, dataset.collab, dataset.audio)
    with timed(log, "validation features"):
        cand_val = add_features(
            cache.load_frame(source / "cand_val.parquet"),
            frozen.split.queries,
            generators,
            pop_val,
            *resources,
        )
        if extra is not None:
            extra.add(cand_val, frozen.split.queries, "val")
    features = feature_columns(cand_val)
    with timed(log, "train rankers on Val-A"):
        models = _train(settings, cand_val, frozen.split, features)
    with timed(log, "compare on Val-B"):
        reports, importance = _compare(settings, cand_val, frozen.split, features, models, pop_val, dataset)
    chosen = max(reports, key=lambda k: reports[k].score)
    log_experiment(
        settings.output.experiments_csv,
        level=level,
        experiment=experiment,
        profile=settings.profile,
        split_id=frozen.split_id,
        report=reports[chosen],
        notes=f"chosen={chosen}; "
        + "; ".join(f"{k}={v.score:.4f}" for k, v in reports.items() if k != chosen),
    )
    del cand_val
    _save_models(settings.cache_dir / f"level{level}", models, features, importance)
    with timed(log, "test: features + prediction + submission"):
        cand_test = add_features(
            cache.load_frame(source / "cand_test.parquet"), dataset.test, generators, pop_full, *resources
        )
        if extra is not None:
            extra.add(cand_test, dataset.test, "test")
        _score(cand_test, models, features)
        check = _write(settings, cand_test, SCORE_COLUMNS[chosen], dataset.test, pop_full, dataset, level)
    text = "\n\n".join(
        [
            format_split_table(frozen),
            *extra_lines,
            f"Val-B comparison (score per scenario):\n{compare_reports(reports)}",
            format_report(reports[chosen], f"Level {level} ({chosen}) on Val-B"),
            "LightGBM feature importance (share of gain):\n" + importance.round(4).to_string(),
            f"submission: {check.path} | {check.rows:,} rows | {check.evaluated_playlists:,} evaluated + "
            f"{check.control_playlists:,} control playlists",
        ]
    )
    return Level3Result(reports, chosen, importance, check, frozen.split_id, text)


def _check_pools(source: Path, split_id: str) -> list[str]:
    needed = ["cand_val.parquet", "cand_test.parquet", "generators.json", "meta.json"]
    missing = [n for n in needed if not (source / n).exists()]
    if missing:
        raise MissingPoolsError(
            f"level-2 artefacts missing in {source}: {missing}. Run `run --level 2` first."
        )
    meta = cache.load_json(source / "meta.json")
    if meta.get("split_id") != split_id:
        raise MissingPoolsError(
            f"level-2 pools were built on split {meta.get('split_id')}, current split is {split_id}: "
            "re-run `run --level 2`."
        )
    return list(cache.load_json(source / "generators.json"))


def _train(settings: Settings, frame: pd.DataFrame, split: ValidationSplit, features: list[str]) -> dict:
    """Split Val-A into fit / early-stopping playlists and train: ``{"lgbm": model, "cat": model|None}``."""
    part = dict(zip(split.queries.ids, split.parts, strict=True))
    frame[PART] = frame[PLAYLIST_ID].map(part)
    a_ids = split.queries.ids[split.parts == "A"]
    rng = np.random.default_rng(settings.seed)
    stop_ids = set(rng.choice(a_ids, int(len(a_ids) * settings.ranking.stop_fraction), replace=False))
    in_a = (frame[PART] == "A").to_numpy()
    is_stop = frame[PLAYLIST_ID].isin(stop_ids).to_numpy()
    r = settings.ranking
    train = sample_training_rows(frame[in_a & ~is_stop], r.max_neg, settings.seed)
    stop = sample_training_rows(frame[in_a & is_stop], r.max_neg, settings.seed + 1)
    log.info("ranker rows: %s train, %s early-stopping", f"{len(train):,}", f"{len(stop):,}")
    models = {"lgbm": lgbm.train_lgbm(train, stop, features, r, settings.seed), "cat": None}
    if r.use_catboost:
        models["cat"] = catboost_ranker.train_catboost(train, stop, features, r, settings.seed)
    return models


def _score(frame: pd.DataFrame, models: dict, features: list[str]) -> None:
    frame["p_lgbm"] = lgbm.predict(models["lgbm"], frame, features)
    if models["cat"] is not None:
        frame["p_cat"] = catboost_ranker.predict(models["cat"], frame, features)
        frame["p_avg"] = rank_average(frame, ["p_lgbm", "p_cat"])


def _compare(settings, frame, split, features, models, pop_val, dataset):
    measure = split.parts == "B"
    val_b = split.select(measure)
    rows = frame[(frame[PART] == "B").to_numpy()].copy()
    _score(rows, models, features)
    fallback = fill_order(pop_val, dataset.catalog)
    reports = {}
    for label, column in SCORE_COLUMNS.items():
        if column in rows:
            top = top_items(rows, column, val_b.queries.ids, N_RECOMMENDATIONS)
            reports[label] = evaluate_predictions(fill_predictions(top, val_b.queries, fallback), val_b)
    return reports, lgbm.importance(models["lgbm"], features, settings.ranking.importance_top)


def _write(settings, frame, column: str, test: Playlists, pop_full, dataset, level: int) -> SubmissionCheck:
    top = top_items(frame, column, test.ids, N_RECOMMENDATIONS)
    preds = fill_predictions(top, test, fill_order(pop_full, dataset.catalog))
    stamp = time.strftime("%Y%m%d-%H%M%S")
    path = Path(settings.output.submissions_dir) / f"submission_{level}_{stamp}.csv"
    return write_submission(path, test, preds, dataset.catalog.song_ids, settings.output.include_controls)


def _save_models(folder: Path, models: dict, features: list[str], importance: pd.Series) -> None:
    cache.save_text(lgbm.model_text(models["lgbm"]), folder / "lgbm.txt")
    cache.save_json(features, folder / "features.json")
    cache.save_json({k: float(v) for k, v in importance.items()}, folder / "importance.json")
