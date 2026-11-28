"""Level 6: rank-average ensemble of trained rankers -> ``submission_6``.

Sources (``ensemble.*``): the level-3 ranker on the level-2 pools (``include_level3``) and one or more level-5
rankers (``plus_tags``: ``""`` = ``level5/``, ``"_planb"`` = ``level5_planb/`` ...). Each source is retrained
from its saved inputs (minutes; no candidate rebuild), scores all validation and test candidates with its own
best model on Val-B, and its scores become within-playlist ranks. Candidate lists are merged per (playlist,
track); a track a source did not propose gets ``ensemble.missing_rank``. The ensemble score is minus the
weighted mean rank. Weights (``ensemble.grid`` per source) are chosen on the Val-A playlists that no source
was trained or tuned on, then everything is reported on Val-B.
"""

from __future__ import annotations

import gc
import itertools
import time
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
import pandas as pd

from deezer_apc.candidates.blend import top_items
from deezer_apc.config import Settings
from deezer_apc.data import cache
from deezer_apc.data.loader import load_dataset
from deezer_apc.domain.grouping import within_group_rank
from deezer_apc.domain.types import ITEM, N_RECOMMENDATIONS, PART, PLAYLIST_ID, ValidationSplit
from deezer_apc.evaluation.metrics import ScoreReport, evaluate_predictions
from deezer_apc.evaluation.reports import compare_reports, format_report, log_experiment
from deezer_apc.features.ranker_features import add_features
from deezer_apc.logging_utils import get_logger, timed
from deezer_apc.pipelines import ranker_common as rc
from deezer_apc.pipelines.common import (
    FrozenSplit,
    fill_order,
    format_split_table,
    get_split,
    training_without,
)
from deezer_apc.pipelines.level3_ranker import SOURCE_LEVEL, check_pools, ranker_data
from deezer_apc.pipelines.level5_plus import (
    MissingArtifactsError,
    get_ranker_split,
    level5_dir,
    load_artifacts,
    plus_ranking,
    val_a_halves,
)
from deezer_apc.ranking.sampling import sample_training_rows
from deezer_apc.submission.writer import SubmissionCheck, fill_predictions, write_submission

log = get_logger(__name__)
LEVEL, EXPERIMENT = 6, "6_ensemble"
KEY = [PLAYLIST_ID, ITEM]


@dataclass
class Source:
    """One ranker's ranks on validation and test candidates."""

    name: str
    val: pd.DataFrame  # playlist_id, item, rank (0 = best inside the playlist)
    test: pd.DataFrame
    holdout: set  # Val-A playlists this source was neither trained nor tuned on
    report: ScoreReport  # its own Val-B report


@dataclass(frozen=True)
class Level6Result:
    """Everything a notebook or the CLI needs to display."""

    reports: dict[str, ScoreReport]
    weights: dict[str, float]
    submission: SubmissionCheck
    split_id: str
    text: str

    @property
    def val_best(self) -> ScoreReport:
        """Val-B report of the ensemble."""
        return self.reports["ensemble"]


def run_level6(settings: Settings) -> Level6Result:
    """Retrain the configured sources, choose ensemble weights on untouched Val-A, measure on Val-B."""
    with timed(log, "load dataset"):
        dataset = load_dataset(settings)
    frozen = get_split(settings, dataset)
    sources: list[Source] = []
    if settings.ensemble.include_level3:
        with timed(log, "source level 3"):
            sources.append(_level3_source(settings, dataset, frozen))
        gc.collect()
    for tag in settings.ensemble.plus_tags:
        with timed(log, f"source level5{tag}"):
            sources.append(_level5_source(settings, dataset, frozen, tag))
        gc.collect()
    if not sources:
        raise ValueError("ensemble: no source configured")
    split = frozen.split
    pop_val = np.bincount(training_without(dataset, split).items, minlength=dataset.catalog.n_items)
    fallback = fill_order(pop_val, dataset.catalog)
    val = _merge([s.val for s in sources], [s.name for s in sources], settings.ensemble.missing_rank)
    common = set.intersection(*(s.holdout for s in sources))
    weights = _choose_weights(settings, val, sources, split, common, fallback)
    val_b = split.select(split.parts == "B")
    val["ens"] = _ens_score(val, weights)
    reports = {s.name: s.report for s in sources}
    reports["ensemble"] = _evaluate(val, "ens", val_b, fallback)
    log_experiment(
        settings.output.experiments_csv,
        level=LEVEL,
        experiment=EXPERIMENT,
        profile=settings.profile,
        split_id=frozen.split_id,
        report=reports["ensemble"],
        notes=f"weights={weights}; choice playlists={len(common)}; "
        + "; ".join(f"{s.name}={s.report.score:.4f}" for s in sources),
    )
    del val
    test = _merge([s.test for s in sources], [s.name for s in sources], settings.ensemble.missing_rank)
    test["ens"] = _ens_score(test, weights)
    pop_full = np.bincount(dataset.train.items, minlength=dataset.catalog.n_items)
    top = top_items(test, "ens", dataset.test.ids, N_RECOMMENDATIONS)
    preds = fill_predictions(top, dataset.test, fill_order(pop_full, dataset.catalog))
    path = Path(settings.output.submissions_dir) / f"submission_{LEVEL}_{time.strftime('%Y%m%d-%H%M%S')}.csv"
    check = write_submission(
        path, dataset.test, preds, dataset.catalog.song_ids, settings.output.include_controls
    )
    text = "\n\n".join(
        [
            format_split_table(frozen),
            f"ensemble weights (chosen on {len(common):,} untouched Val-A playlists): {weights}",
            f"Val-B comparison (score per scenario):\n{compare_reports(reports)}",
            format_report(reports["ensemble"], "Level 6 (ensemble) on Val-B"),
            f"submission: {check.path} | {check.rows:,} rows | {check.evaluated_playlists:,} evaluated + "
            f"{check.control_playlists:,} control playlists",
        ]
    )
    return Level6Result(reports, weights, check, frozen.split_id, text)


def _ranked(frame: pd.DataFrame, column: str) -> pd.DataFrame:
    codes = pd.factorize(frame[PLAYLIST_ID].to_numpy())[0]
    out = frame[KEY].copy()
    out["rank"] = within_group_rank(codes, frame[column].to_numpy()).astype(np.int32)
    return out


def _level3_source(settings: Settings, dataset, frozen: FrozenSplit) -> Source:
    split = frozen.split
    folder = settings.cache_dir / f"level{SOURCE_LEVEL}"
    generators = check_pools(folder, frozen.split_id)
    pop_val = np.bincount(training_without(dataset, split).items, minlength=dataset.catalog.n_items)
    pop_full = np.bincount(dataset.train.items, minlength=dataset.catalog.n_items)
    data = ranker_data(settings, dataset, split, generators, pop_val, folder)
    models = rc.train_models(settings, data.train, data.stop, data.features)
    reports, choice = rc.assess(
        settings,
        data.frame,
        split,
        data.holdout_ids,
        models,
        data.features,
        fill_order(pop_val, dataset.catalog),
    )
    chosen = max(reports, key=lambda k: reports[k].score)
    rc.score(data.frame, models, data.features)
    val = _ranked(data.frame, rc.apply_choice(data.frame, chosen, choice))
    features, holdout = data.features, data.holdout_ids
    del data
    test = add_features(
        cache.load_frame(folder / "cand_test.parquet"),
        dataset.test,
        generators,
        pop_full,
        dataset.catalog,
        dataset.collab,
        dataset.audio,
    )
    rc.score(test, models, features)
    log.info("source level3: %s on Val-B %.4f", chosen, reports[chosen].score)
    test_ranks = _ranked(test, rc.apply_choice(test, chosen, choice))
    return Source("level3", val, test_ranks, holdout, reports[chosen])


def level5_variant(settings: Settings, tag: str) -> Settings:
    """Settings of the level-5 variant ``tag``, with the ranker split its frames were built on."""
    s = plus_ranking(replace(settings, plus=replace(settings.plus, tag=tag)))
    path = level5_dir(s) / "artifacts.json"
    if path.exists():
        saved = cache.load_json(path).get("fingerprint", {}).get("plus", {})
        built = {k: saved[k] for k in ("ranker_playlists", "ranker_seed") if k in saved}
        s = replace(s, plus=replace(s.plus, **built))
    return s


def _level5_source(settings: Settings, dataset, frozen: FrozenSplit, tag: str) -> Source:
    s = level5_variant(settings, tag)
    art = load_artifacts(s, frozen, get_ranker_split(s, dataset, frozen), strict=False)
    if art is None:
        raise MissingArtifactsError(
            f"ensemble: no level-5 feature frames in {level5_dir(s)} (run --level 5 first)"
        )
    split = frozen.split
    stop = sample_training_rows(
        art.val_frame[(art.val_frame[PART] == "A").to_numpy()], s.ranking.max_neg, s.seed + 1
    )
    models = rc.train_models(s, art.train_rows, stop, art.features)
    holdout = val_a_halves(split, s.seed)[1]
    fallback = fill_order(art.pop_val, dataset.catalog)
    reports, choice = rc.assess(s, art.val_frame, split, holdout, models, art.features, fallback)
    chosen = max(reports, key=lambda k: reports[k].score)
    rc.score(art.val_frame, models, art.features)
    val = _ranked(art.val_frame, rc.apply_choice(art.val_frame, chosen, choice))
    del art.val_frame, art.train_rows
    test = cache.load_frame(level5_dir(s) / "test_frame.parquet")
    rc.score(test, models, art.features)
    log.info("source level5%s: %s on Val-B %.4f", tag, chosen, reports[chosen].score)
    test_ranks = _ranked(test, rc.apply_choice(test, chosen, choice))
    return Source(f"level5{tag}", val, test_ranks, holdout, reports[chosen])


def _merge(frames: list[pd.DataFrame], names: list[str], missing_rank: int) -> pd.DataFrame:
    merged = None
    for frame, name in zip(frames, names, strict=True):
        part = frame.rename(columns={"rank": f"rank_{name}"})
        merged = part if merged is None else merged.merge(part, on=KEY, how="outer")
    for name in names:
        merged[f"rank_{name}"] = merged[f"rank_{name}"].fillna(missing_rank).astype(np.float32)
    return merged.sort_values(PLAYLIST_ID, kind="stable").reset_index(drop=True)


def _ens_score(frame: pd.DataFrame, weights: dict[str, float]) -> np.ndarray:
    total = sum(weights.values())
    out = np.zeros(len(frame), np.float32)
    for name, w in weights.items():
        if w:
            out -= np.float32(w / total) * frame[f"rank_{name}"].to_numpy()
    return out


def _evaluate(frame: pd.DataFrame, column: str, split: ValidationSplit, fallback: np.ndarray) -> ScoreReport:
    rows = frame[frame[PLAYLIST_ID].isin(set(split.queries.ids)).to_numpy()]
    top = top_items(rows, column, split.queries.ids, N_RECOMMENDATIONS)
    return evaluate_predictions(fill_predictions(top, split.queries, fallback), split)


def _choose_weights(settings, val, sources, split, common, fallback) -> dict[str, float]:
    """Best weight combination (grid per source, not all zero) on the untouched Val-A playlists."""
    names = [s.name for s in sources]
    if len(names) == 1:
        return {names[0]: 1.0}
    choice_split = split.select(pd.Index(split.queries.ids).isin(common))
    rows = val[val[PLAYLIST_ID].isin(common).to_numpy()].copy()
    best, best_score = None, -1.0
    for combo in itertools.product(settings.ensemble.grid, repeat=len(names)):
        if not any(combo):
            continue
        weights = dict(zip(names, combo, strict=True))
        rows["ens"] = _ens_score(rows, weights)
        score = _evaluate(rows, "ens", choice_split, fallback).score
        if score > best_score + 1e-9:
            best, best_score = weights, score
    log.info(
        "ensemble weights %s (score %.4f on %d untouched Val-A playlists)", best, best_score, len(common)
    )
    return best
