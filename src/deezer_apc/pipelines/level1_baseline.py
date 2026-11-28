"""Level 1 baseline: popularity + exact title + co-occurrence, fixed z-score blend -> ``submission_1``.

Steps:
1. Load the dataset (cached) and the frozen validation split (built on first use).
2. Fit generators on training playlists **without** the validation playlists; build validation candidates.
3. Blend with the fixed per-scenario weights of ``level1.weights``; score Val-B (final filled top-50 lists),
   next to popularity alone; append the result to ``outputs/experiments.csv``.
4. Refit generators on all training playlists, build test candidates, blend, fill to 50, write and validate
   ``outputs/submissions/submission_1_<timestamp>.csv``.
"""

from __future__ import annotations

import gc
import time
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from deezer_apc.candidates.blend import add_zscores, apply_blend, top_items
from deezer_apc.candidates.builder import build_candidates, candidate_recall
from deezer_apc.candidates.context import Context
from deezer_apc.candidates.registry import make_generators
from deezer_apc.config import Settings
from deezer_apc.data.dataset import Dataset
from deezer_apc.data.loader import load_dataset
from deezer_apc.domain.types import BLEND, N_RECOMMENDATIONS, ValidationSplit, score_col
from deezer_apc.evaluation.metrics import ScoreReport, evaluate_predictions
from deezer_apc.evaluation.reports import compare_reports, format_report, log_experiment
from deezer_apc.logging_utils import get_logger, timed
from deezer_apc.pipelines.common import fill_order, format_split_table, get_split, training_without
from deezer_apc.submission.writer import SubmissionCheck, fill_predictions, write_submission

log = get_logger(__name__)
LEVEL = 1
EXPERIMENT = "1_baseline"
MEASURE_PART = "B"


@dataclass(frozen=True)
class Level1Result:
    """Everything a notebook or the CLI needs to display."""

    val_blend: ScoreReport
    val_popularity: ScoreReport | None
    candidate_recall: pd.DataFrame
    submission: SubmissionCheck
    split_id: str
    text: str


def run_level1(settings: Settings) -> Level1Result:
    """Run level 1 end to end (validation score + test submission)."""
    names = list(settings.level1.generators)
    with timed(log, "load dataset"):
        dataset = load_dataset(settings)
    frozen = get_split(settings, dataset)
    with timed(log, "validation: fit + candidates"):
        reports, recall = _validate(settings, dataset, frozen.split, names)
    log_experiment(
        settings.output.experiments_csv,
        level=LEVEL,
        experiment=EXPERIMENT,
        profile=settings.profile,
        split_id=frozen.split_id,
        report=reports["level 1 blend"],
        notes=f"generators={'+'.join(names)}; popularity alone={_score(reports.get('popularity'))}",
    )
    gc.collect()
    with timed(log, "test: refit + candidates + submission"):
        check = _predict_test(settings, dataset, names)
    text = "\n\n".join(
        [
            format_split_table(frozen),
            "Candidate recall (share of hidden tracks found), all validation playlists:\n"
            + recall.to_string(),
            f"Val-{MEASURE_PART} comparison (score per scenario):\n" + compare_reports(reports),
            format_report(reports["level 1 blend"], f"Level 1 on Val-{MEASURE_PART}"),
            f"submission: {check.path} | {check.rows:,} rows | {check.evaluated_playlists:,} evaluated + "
            f"{check.control_playlists:,} control playlists",
        ]
    )
    return Level1Result(
        reports["level 1 blend"], reports.get("popularity"), recall, check, frozen.split_id, text
    )


def _validate(settings: Settings, dataset: Dataset, split: ValidationSplit, names: list[str]):
    ctx = Context(training_without(dataset, split), dataset.catalog.n_items)
    gens = make_generators(names, ctx, settings.candidates)
    pool = build_candidates(
        gens, split.queries, settings.candidates, (split.hidden_offsets, split.hidden_items)
    )
    recall = candidate_recall(pool, split.queries, split.n_hidden)
    frame = apply_blend(add_zscores(pool.frame, names), settings.level1.weights)
    fallback = fill_order(ctx, dataset.catalog)
    columns = {"level 1 blend": BLEND}
    if "pop" in names:
        columns = {"popularity": score_col("pop"), **columns}
    measure = split.parts == MEASURE_PART
    reports = {}
    for label, column in columns.items():
        top = top_items(frame, column, split.queries.ids, N_RECOMMENDATIONS)
        preds = fill_predictions(top, split.queries, fallback)
        reports[label] = evaluate_predictions(preds[measure], split.select(measure))
    return reports, recall


def _predict_test(settings: Settings, dataset: Dataset, names: list[str]) -> SubmissionCheck:
    ctx = Context(dataset.train, dataset.catalog.n_items)
    gens = make_generators(names, ctx, settings.candidates)
    pool = build_candidates(gens, dataset.test, settings.candidates)
    frame = apply_blend(add_zscores(pool.frame, names), settings.level1.weights)
    top = top_items(frame, BLEND, dataset.test.ids, N_RECOMMENDATIONS)
    preds = fill_predictions(top, dataset.test, fill_order(ctx, dataset.catalog))
    path = Path(settings.output.submissions_dir) / f"submission_{LEVEL}_{time.strftime('%Y%m%d-%H%M%S')}.csv"
    return write_submission(path, dataset.test, preds, dataset.catalog.song_ids)


def _score(report: ScoreReport | None) -> str:
    return "n/a" if report is None else f"{report.score:.4f}"
