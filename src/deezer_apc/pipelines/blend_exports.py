"""Rank exports of level-5 runs and ``blend``: rank-average two or more exported rankers -> ``submission_7``.

Every ``run --level 5`` writes ``<output.dir>/exports/ranks_<profile><tag>_<time>.parquet``: the best
``output.export_top`` tracks per playlist of the chosen model, for the Val-A choice half (the playlists the
per-scenario choice used, never trained on), Val-B and the test playlists. Track and playlist ids are strings,
so a file made on another machine (same frozen split) can be read. Metadata: split id, Val-B score, name.

``blend --inputs a.parquet b.parquet`` merges the files per (playlist, track): score = minus the weighted
mean rank; a track a file does not list counts as rank ``export_top``. Weights come from
``output.blend_grid`` per file (the all-on-one-file corners included, so the blend can always fall back to
the best single file), chosen on the Val-A choice half; the result is measured on Val-B and written as
``submission_7`` with a VERDICT against the inputs' own Val-B scores and this machine's best earlier run.

Per scenario: after the global weights, each scenario may get its own weights (best on that scenario's Val-A
choice playlists), but only when they beat the global weights there by ``output.blend_scenario_margin``
and the scenario has at least ``output.blend_scenario_min_n`` choice playlists (the max over many weight
combinations on a few hundred playlists clears a small margin by chance; in practice only title_10 qualifies).
"""

from __future__ import annotations

import itertools
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from deezer_apc.candidates.blend import top_items
from deezer_apc.config import Settings
from deezer_apc.data import cache
from deezer_apc.data.loader import load_dataset
from deezer_apc.domain.grouping import within_group_rank
from deezer_apc.domain.types import ITEM, N_RECOMMENDATIONS, PLAYLIST_ID, ValidationSplit
from deezer_apc.evaluation.metrics import ScoreReport, evaluate_predictions
from deezer_apc.evaluation.reports import (
    champion_verdict,
    compare_reports,
    format_report,
    log_experiment,
    previous_best,
)
from deezer_apc.logging_utils import get_logger, timed
from deezer_apc.pipelines.common import fill_order, get_split, training_without
from deezer_apc.submission.writer import SubmissionCheck, fill_predictions, write_submission

log = get_logger(__name__)
LEVEL, EXPERIMENT = 7, "7_blend"
EXPORT_FORMAT = "deezer_apc.ranks.v2"
KEY = [PLAYLIST_ID, ITEM]


def export_path(settings: Settings, stamp: str) -> Path:
    """``<output.dir>/exports/ranks_<profile><plus.tag>_<stamp>.parquet`` (one file per run)."""
    return (
        Path(settings.output.dir) / "exports" / f"ranks_{settings.profile}{settings.plus.tag}_{stamp}.parquet"
    )


def export_ranks(
    settings: Settings,
    split_id: str,
    val_rows: pd.DataFrame,
    test_rows: pd.DataFrame,
    column: str,
    song_ids: np.ndarray,
    choice_ids: set,
    val_b_score: float,
) -> Path:
    """Write the best ``output.export_top`` tracks per playlist by ``column`` (validation + test rows)."""
    top = settings.output.export_top
    parts = []
    for part, frame in (("val", val_rows), ("test", test_rows)):
        codes = pd.factorize(frame[PLAYLIST_ID].to_numpy())[0]
        rank = within_group_rank(codes, frame[column].to_numpy())
        keep = rank < top
        parts.append(
            pd.DataFrame(
                {
                    PLAYLIST_ID: frame[PLAYLIST_ID].to_numpy()[keep].astype(str),
                    "song_id": song_ids[frame[ITEM].to_numpy()[keep]].astype(str),
                    "rank": rank[keep].astype(np.int16),
                    "part": part,
                }
            )
        )
    name = f"{settings.profile}{settings.plus.tag}"
    meta = {
        "format": EXPORT_FORMAT,
        "name": name,
        "split_id": split_id,
        "val_b": round(float(val_b_score), 6),
        "export_top": top,
        "choice_ids": sorted(str(i) for i in choice_ids),
    }
    path = export_path(settings, time.strftime("%Y%m%d-%H%M%S"))
    frame = pd.concat(parts, ignore_index=True)
    cache.save_frame_with_meta(frame, meta, path)
    log.info("exported ranks of %s (Val-B %.4f): %s rows -> %s", name, val_b_score, f"{len(frame):,}", path)
    return path


@dataclass
class Source:
    """One exported ranker, mapped onto this machine's catalogue and playlists."""

    name: str
    val: pd.DataFrame  # playlist_id, item, rank
    test: pd.DataFrame
    choice_ids: set
    val_b: float  # Val-B score on its own machine
    report: ScoreReport  # Val-B score recomputed here


@dataclass(frozen=True)
class BlendResult:
    """Reports per source and for the blend, chosen weights, submission and printable text."""

    reports: dict[str, ScoreReport]
    weights: dict[str, float]
    submission: SubmissionCheck
    verdict: str
    text: str


def run_blend(settings: Settings, paths: list[str]) -> BlendResult:
    """Blend exported rank files (same frozen split), choose weights on Val-A, measure on Val-B, write."""
    if len(paths) < 2:
        raise ValueError("blend: give at least two export files (--inputs a.parquet b.parquet)")
    with timed(log, "load dataset"):
        dataset = load_dataset(settings)
    frozen = get_split(settings, dataset)
    split = frozen.split
    pop_val = np.bincount(training_without(dataset, split).items, minlength=dataset.catalog.n_items)
    fallback = fill_order(pop_val, dataset.catalog)
    val_b = split.select(split.parts == "B")
    sources: list[Source] = []
    for path in paths:
        sources.append(_load(Path(path), dataset, frozen, val_b, fallback, {s.name for s in sources}))
    missing = max(int(settings.output.export_top), 1)
    val = _merge([s.val for s in sources], [s.name for s in sources], missing)
    common = set.intersection(*(s.choice_ids for s in sources))
    if not common:
        raise ValueError("blend: the files share no Val-A choice playlists (different splits or seeds?)")
    weights, by_scenario = _choose(settings, val, [s.name for s in sources], split, common, fallback)
    val["blend_global"] = _score(val, weights)
    val_scen = _scenario_of(val, split.queries)
    val["blend_score"] = _score_by_scenario(val, weights, by_scenario, val_scen)
    reports = {s.name: s.report for s in sources}
    reports["blend (global weights)"] = _evaluate(val, "blend_global", val_b, fallback)
    reports["blend"] = _evaluate(val, "blend_score", val_b, fallback)
    previous = previous_best(
        settings.output.experiments_csv, settings.profile, frozen.split_id, (5, 6, LEVEL)
    )
    best_source = max(sources, key=lambda s: s.val_b)
    floor = {
        "score": best_source.val_b,
        "level": "5",
        "experiment": best_source.name,
        "timestamp": "its machine",
    }
    if previous is None or floor["score"] > previous["score"]:
        previous = floor
    log_experiment(
        settings.output.experiments_csv,
        level=LEVEL,
        experiment=EXPERIMENT,
        profile=settings.profile,
        split_id=frozen.split_id,
        report=reports["blend"],
        notes=f"weights={weights}; " + "; ".join(f"{s.name}={s.report.score:.4f}" for s in sources),
    )
    test = _merge([s.test for s in sources], [s.name for s in sources], missing)
    test["blend_score"] = _score_by_scenario(test, weights, by_scenario, _scenario_of(test, dataset.test))
    pop_full = np.bincount(dataset.train.items, minlength=dataset.catalog.n_items)
    top = top_items(test, "blend_score", dataset.test.ids, N_RECOMMENDATIONS)
    preds = fill_predictions(top, dataset.test, fill_order(pop_full, dataset.catalog))
    out = Path(settings.output.submissions_dir) / f"submission_{LEVEL}_{time.strftime('%Y%m%d-%H%M%S')}.csv"
    check = write_submission(
        out, dataset.test, preds, dataset.catalog.song_ids, settings.output.include_controls
    )
    verdict = champion_verdict(
        reports["blend"].score, previous, settings.output.champion_margin, str(check.path)
    )
    log.info("%s", verdict)
    text = "\n\n".join(
        [
            "inputs:\n"
            + "\n".join(
                f"  {s.name}: Val-B {s.val_b:.4f} on its machine, {s.report.score:.4f} recomputed here"
                for s in sources
            ),
            f"weights (chosen on {len(common):,} Val-A choice playlists): {weights}",
            "per-scenario weights (margin "
            f"{settings.output.blend_scenario_margin}): {by_scenario or 'none, global weights everywhere'}",
            f"Val-B comparison (score per scenario):\n{compare_reports(reports)}",
            format_report(reports["blend"], "Blend on Val-B"),
            f"submission: {check.path} | {check.rows:,} rows | {check.evaluated_playlists:,} evaluated + "
            f"{check.control_playlists:,} control playlists",
            verdict,
        ]
    )
    return BlendResult(reports, weights, check, verdict, text)


def _load(path: Path, dataset, frozen, val_b: ValidationSplit, fallback: np.ndarray, taken: set) -> Source:
    frame, meta = cache.load_frame_with_meta(path)
    if meta is None or meta.get("format") != EXPORT_FORMAT:
        raise ValueError(f"{path}: not a rank export of this version")
    if meta["split_id"] != frozen.split_id:
        raise ValueError(
            f"{path}: split {meta['split_id']}, this machine uses {frozen.split_id} (must be equal)"
        )
    name = meta["name"]
    while name in taken:
        name += "_2"
    items = pd.Index(dataset.catalog.song_ids.astype(str)).get_indexer(frame["song_id"].to_numpy())
    split = frozen.split
    ids = np.concatenate([split.queries.ids, dataset.test.ids]).astype(object)
    rows = pd.Index(ids.astype(str)).get_indexer(frame[PLAYLIST_ID].to_numpy())
    known = (items >= 0) & (rows >= 0)
    if known.mean() < 0.99:
        raise ValueError(
            f"{path}: only {100 * known.mean():.2f}% of rows match this machine's catalogue / ids"
        )
    mapped = pd.DataFrame(
        {
            PLAYLIST_ID: ids[rows[known]],
            ITEM: items[known].astype(np.int64),
            "rank": frame["rank"].to_numpy()[known].astype(np.int32),
        }
    )
    is_val = frame["part"].to_numpy()[known] == "val"
    val, test = mapped[is_val].reset_index(drop=True), mapped[~is_val].reset_index(drop=True)
    choice_ids = set(meta["choice_ids"]) & set(split.queries.ids.astype(str))
    report = _evaluate(val.assign(s=-val["rank"].to_numpy(np.float32)), "s", val_b, fallback)
    log.info("%s: Val-B %.4f on its machine, %.4f here", name, meta["val_b"], report.score)
    if abs(report.score - meta["val_b"]) > 0.002:
        log.warning("%s: Val-B differs from its machine by more than 0.002 (data / split differ?)", name)
    return Source(name, val, test, choice_ids, float(meta["val_b"]), report)


def _merge(frames: list[pd.DataFrame], names: list[str], missing: int) -> pd.DataFrame:
    merged = None
    for frame, name in zip(frames, names, strict=True):
        part = frame.rename(columns={"rank": f"rank_{name}"})
        merged = part if merged is None else merged.merge(part, on=KEY, how="outer")
    for name in names:
        merged[f"rank_{name}"] = merged[f"rank_{name}"].fillna(missing).astype(np.float32)
    return merged.sort_values(PLAYLIST_ID, kind="stable").reset_index(drop=True)


def _score(frame: pd.DataFrame, weights: dict[str, float]) -> np.ndarray:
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


def _choose(settings: Settings, val, names, split, common, fallback) -> tuple[dict, dict]:
    """``(global weights, {scenario: weights})`` chosen on the Val-A choice playlists (module docstring)."""
    choice_split = split.select(pd.Index(split.queries.ids.astype(str)).isin(common))
    rows = val[val[PLAYLIST_ID].astype(str).isin(common).to_numpy()].copy()
    tried = []
    for combo in itertools.product(settings.output.blend_grid, repeat=len(names)):
        if not any(combo):
            continue
        weights = dict(zip(names, combo, strict=True))
        rows["s"] = _score(rows, weights)
        tried.append((weights, _evaluate(rows, "s", choice_split, fallback)))
    best, best_report = max(tried, key=lambda wr: wr[1].score)
    log.info("blend weights %s (%.4f on %d Val-A choice playlists)", best, best_report.score, len(common))
    by_scenario = {}
    base = best_report.per_scenario["score"]
    sizes = best_report.per_scenario["playlists"]
    for scen in base.index:
        weights, report = max(tried, key=lambda wr: wr[1].per_scenario["score"].get(scen, -1.0))
        gain = report.per_scenario["score"][scen] - base[scen]
        n = int(sizes[scen])
        big = n >= settings.output.blend_scenario_min_n
        if weights != best and gain > settings.output.blend_scenario_margin and big:
            by_scenario[str(scen)] = weights
        log.info(
            "  %s (%d choice playlists): best own weights %s, %+.4f vs global -> %s",
            scen,
            n,
            weights,
            gain,
            "own" if str(scen) in by_scenario else "global",
        )
    return best, by_scenario


def _scenario_of(frame: pd.DataFrame, queries) -> np.ndarray:
    """Scenario string of every row (from the playlists' scenarios)."""
    ids = pd.Index(np.asarray(queries.ids).astype(str))
    scen = np.array([str(s) for s in queries.scenarios], dtype=object)
    return scen[ids.get_indexer(frame[PLAYLIST_ID].astype(str).to_numpy())]


def _score_by_scenario(frame: pd.DataFrame, weights: dict, by_scenario: dict, scen: np.ndarray) -> np.ndarray:
    """Global-weight scores, replaced by the scenario's own weights where it has some."""
    out = _score(frame, weights)
    for name, own in by_scenario.items():
        rows = scen == name
        if rows.any():
            out[rows] = _score(frame.loc[rows], own)
    return out
