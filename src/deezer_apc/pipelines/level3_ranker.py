"""Level 3 learned ranker on the level-2 candidate pools -> ``submission_3``.

Steps:
1. Load the dataset, the frozen split and the level-2 artefacts (``<cache_dir>/<profile>/level2/``); the pools
   must come from the same split.
2. Add ranker features (validation pool with training popularity *without* validation playlists, test pool
   with all training playlists, mirroring how the generators were fitted).
3. Train LightGBM LambdaRank (+ CatBoost YetiRank) on sampled Val-A rows, early-stopping on a held-out
   slice of Val-A playlists (``ranking.stop_fraction``), so Val-B stays an honest measurement. That slice
   also serves the optional per-scenario model choice (``ranking.per_scenario``).
4. Compare on Val-B (final filled top-50 lists): level-2 blend, LightGBM, CatBoost, rank average (and the
   per-scenario choice). Keep the best, log it, predict the test pool, write ``submission_<level>``.

Artefacts (``<cache_dir>/<profile>/level<k>/``): ``lgbm.txt`` (first LightGBM model), ``features.json``,
``importance.json`` (LightGBM gain shares).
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
from deezer_apc.domain.types import N_RECOMMENDATIONS, PART, PLAYLIST_ID, Playlists, ValidationSplit
from deezer_apc.evaluation.metrics import ScoreReport
from deezer_apc.evaluation.reports import compare_reports, format_report, log_experiment
from deezer_apc.features.ranker_features import add_features, feature_columns
from deezer_apc.logging_utils import get_logger, timed
from deezer_apc.pipelines import ranker_common as rc
from deezer_apc.pipelines.common import fill_order, format_split_table, get_split, training_without
from deezer_apc.ranking import lgbm
from deezer_apc.ranking.sampling import sample_training_rows
from deezer_apc.submission.writer import SubmissionCheck, fill_predictions, write_submission

log = get_logger(__name__)
LEVEL, EXPERIMENT = 3, "3_ranker"
SOURCE_LEVEL = 2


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


@dataclass
class RankerData:
    """Validation frame with features, the training / early-stopping rows and the hold-out playlists."""

    frame: pd.DataFrame
    train: pd.DataFrame
    stop: pd.DataFrame
    holdout_ids: set
    features: list[str]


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
    generators = check_pools(source, frozen.split_id)
    extra_lines = extra.prepare(settings, dataset, frozen.split) if extra is not None else []
    pop_val = np.bincount(training_without(dataset, frozen.split).items, minlength=dataset.catalog.n_items)
    pop_full = np.bincount(dataset.train.items, minlength=dataset.catalog.n_items)
    with timed(log, "validation features"):
        data = ranker_data(settings, dataset, frozen.split, generators, pop_val, source, extra)
    with timed(log, "train rankers on Val-A"):
        models = rc.train_models(settings, data.train, data.stop, data.features)
    fallback = fill_order(pop_val, dataset.catalog)
    reports, choice = rc.assess(
        settings, data.frame, frozen.split, data.holdout_ids, models, data.features, fallback
    )
    importance = lgbm.importance(models.lgbm[0], data.features, settings.ranking.importance_top)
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
    features = data.features
    del data
    _save_models(settings.cache_dir / f"level{level}", models, features, importance)
    with timed(log, "test: features + prediction + submission"):
        cand_test = add_features(
            cache.load_frame(source / "cand_test.parquet"),
            dataset.test,
            generators,
            pop_full,
            dataset.catalog,
            dataset.collab,
            dataset.audio,
        )
        if extra is not None:
            extra.add(cand_test, dataset.test, "test")
        rc.score(cand_test, models, features)
        column = rc.apply_choice(cand_test, chosen, choice)
        check = write_ranked(settings, cand_test, column, dataset, pop_full, level)
    text = "\n\n".join(
        [
            format_split_table(frozen),
            *extra_lines,
            f"Val-B comparison (score per scenario):\n{compare_reports(reports)}",
            *([f"per-scenario choice (made on held-out Val-A): {choice}"] if choice else []),
            format_report(reports[chosen], f"Level {level} ({chosen}) on Val-B"),
            "LightGBM feature importance (share of gain):\n" + importance.round(4).to_string(),
            f"submission: {check.path} | {check.rows:,} rows | {check.evaluated_playlists:,} evaluated + "
            f"{check.control_playlists:,} control playlists",
        ]
    )
    return Level3Result(reports, chosen, importance, check, frozen.split_id, text)


def check_pools(source: Path, split_id: str) -> list[str]:
    """Generator names of valid level-2 pools in ``source`` (raises :class:`MissingPoolsError` otherwise)."""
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


def ranker_data(
    settings: Settings,
    dataset,
    split: ValidationSplit,
    generators: list[str],
    pop_val: np.ndarray,
    source: Path,
    extra: ExtraFeatures | None = None,
) -> RankerData:
    """Validation features, then Val-A split into training and held-out (early stopping) playlists."""
    frame = add_features(
        cache.load_frame(source / "cand_val.parquet"),
        split.queries,
        generators,
        pop_val,
        dataset.catalog,
        dataset.collab,
        dataset.audio,
    )
    if extra is not None:
        extra.add(frame, split.queries, "val")
    features = feature_columns(frame)
    frame[PART] = frame[PLAYLIST_ID].map(dict(zip(split.queries.ids, split.parts, strict=True)))
    train, stop, holdout = holdout_rows(settings, frame, split)
    return RankerData(frame, train, stop, holdout, features)


def holdout_rows(
    settings: Settings, frame: pd.DataFrame, split: ValidationSplit
) -> tuple[pd.DataFrame, pd.DataFrame, set]:
    """Sampled training rows (Val-A minus hold-out), early-stopping rows (hold-out) and hold-out playlist ids.

    The hold-out is a seeded ``ranking.stop_fraction`` share of the Val-A playlists.
    """
    a_ids = split.queries.ids[split.parts == "A"]
    rng = np.random.default_rng(settings.seed)
    holdout = set(rng.choice(a_ids, int(len(a_ids) * settings.ranking.stop_fraction), replace=False))
    in_a = (frame[PART] == "A").to_numpy()
    is_hold = frame[PLAYLIST_ID].isin(holdout).to_numpy()
    r = settings.ranking
    train = sample_training_rows(frame[in_a & ~is_hold], r.max_neg, settings.seed)
    stop = sample_training_rows(frame[in_a & is_hold], r.max_neg, settings.seed + 1)
    log.info("ranker rows: %s train, %s early-stopping", f"{len(train):,}", f"{len(stop):,}")
    return train, stop, holdout


def write_ranked(settings, frame, column: str, dataset, pop_full, level: int) -> SubmissionCheck:
    """Top 50 by ``column``, filled with popular tracks, written as ``submission_<level>_<timestamp>``."""
    top = top_items(frame, column, dataset.test.ids, N_RECOMMENDATIONS)
    preds = fill_predictions(top, dataset.test, fill_order(pop_full, dataset.catalog))
    stamp = time.strftime("%Y%m%d-%H%M%S")
    path = Path(settings.output.submissions_dir) / f"submission_{level}_{stamp}.csv"
    return write_submission(
        path, dataset.test, preds, dataset.catalog.song_ids, settings.output.include_controls
    )


def _save_models(folder: Path, models: rc.Models, features: list[str], importance: pd.Series) -> None:
    cache.save_text(lgbm.model_text(models.lgbm[0]), folder / "lgbm.txt")
    cache.save_json(features, folder / "features.json")
    cache.save_json({k: float(v) for k, v in importance.items()}, folder / "importance.json")
