"""Shared run for the blend levels (1 and 2): generators -> candidates -> z-score blend -> submission.

Steps:
1. Load the dataset (cached) and the frozen validation split (built on first use).
2. Fit generators on training playlists **without** the validation playlists; build validation candidates.
3. Blend with the configured weights; optionally tune them per scenario on **Val-A**; score everything
   on **Val-B** (final filled top-50 lists), next to popularity alone. Keep the better of fixed / tuned
   weights on Val-B and append the result to ``outputs/experiments.csv``.
4. Refit generators on all training playlists, build test candidates, blend, fill to 50, write and validate
   ``outputs/submissions/submission_<level>_<timestamp>.csv``.

Artefacts with ``save_pools`` (``<cache_dir>/<profile>/level<k>/``): ``cand_val.parquet`` /
``cand_test.parquet`` (candidate frames, see ``candidates.builder``), ``weights.json`` (blend weights used),
``generators.json``.
"""

from __future__ import annotations

import gc
import time
from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd

from deezer_apc.candidates.base import Generator
from deezer_apc.candidates.blend import add_zscores, apply_blend, top_items, tune_weights
from deezer_apc.candidates.builder import build_candidates, candidate_recall
from deezer_apc.candidates.context import Context
from deezer_apc.candidates.registry import Resources, make_generators
from deezer_apc.config import Settings
from deezer_apc.data import cache
from deezer_apc.data.dataset import Dataset
from deezer_apc.data.loader import load_dataset
from deezer_apc.domain.types import BLEND, N_RECOMMENDATIONS, ValidationSplit, score_col
from deezer_apc.evaluation.metrics import ScoreReport, evaluate_predictions
from deezer_apc.evaluation.reports import compare_reports, format_report, log_experiment
from deezer_apc.logging_utils import get_logger, timed
from deezer_apc.pipelines.common import fill_order, format_split_table, get_split, training_without
from deezer_apc.submission.writer import SubmissionCheck, fill_predictions, write_submission

log = get_logger(__name__)
MEASURE_PART = "B"
TUNE_PART = "A"
POPULARITY, FIXED, TUNED = "popularity", "fixed weights", "tuned weights"


@dataclass(frozen=True)
class LevelSpec:
    """What a blend level uses."""

    level: int
    experiment: str
    generators: list[str]
    weights: dict[str, dict[str, float]]
    tune: bool
    save_pools: bool = False


@dataclass
class ValidationOutcome:
    """Validation results of one configuration."""

    reports: dict[str, ScoreReport]
    chosen: str
    weights: dict[str, dict[str, float]]
    generators: list[str]
    recall: pd.DataFrame
    frame: pd.DataFrame = field(repr=False)

    @property
    def best(self) -> ScoreReport:
        """Val-B report of the chosen blend."""
        return self.reports[self.chosen]


@dataclass(frozen=True)
class LevelResult:
    """Everything a notebook or the CLI needs to display."""

    level: int
    reports: dict[str, ScoreReport]
    chosen: str
    weights: dict[str, dict[str, float]]
    candidate_recall: pd.DataFrame
    submission: SubmissionCheck
    split_id: str
    text: str

    @property
    def val_blend(self) -> ScoreReport:
        """Val-B report of the blend used for the submission."""
        return self.reports[self.chosen]

    @property
    def val_popularity(self) -> ScoreReport | None:
        """Val-B report of popularity alone (if the ``pop`` generator is used)."""
        return self.reports.get(POPULARITY)


def resources_of(dataset: Dataset) -> Resources:
    """Catalogue data handed to the generators."""
    return Resources(artist=dataset.catalog.artist, collab=dataset.collab, audio=dataset.audio)


def run_level(settings: Settings, spec: LevelSpec) -> LevelResult:
    """Run a blend level end to end (validation score + test submission)."""
    with timed(log, "load dataset"):
        dataset = load_dataset(settings)
    frozen = get_split(settings, dataset)
    with timed(log, f"level {spec.level} validation"):
        outcome = score_validation(settings, dataset, frozen.split, spec)
    log_experiment(
        settings.output.experiments_csv,
        level=spec.level,
        experiment=spec.experiment,
        profile=settings.profile,
        split_id=frozen.split_id,
        report=outcome.best,
        notes=_notes(outcome),
    )
    folder = settings.cache_dir / f"level{spec.level}"
    if spec.save_pools:
        cache.save_frame(outcome.frame, folder / "cand_val.parquet")
        cache.save_json(outcome.weights, folder / "weights.json")
        cache.save_json(outcome.generators, folder / "generators.json")
        cache.save_json({"split_id": frozen.split_id, "chosen": outcome.chosen}, folder / "meta.json")
    frame_note = outcome.recall
    del outcome.frame
    gc.collect()
    with timed(log, f"level {spec.level} test: refit + candidates + submission"):
        check = _predict_test(settings, dataset, spec, outcome, folder)
    text = "\n\n".join(
        [
            format_split_table(frozen),
            "Candidate recall (share of hidden tracks found), all validation playlists:\n"
            + frame_note.to_string(),
            f"Val-{MEASURE_PART} comparison (score per scenario):\n" + compare_reports(outcome.reports),
            format_report(outcome.best, f"Level {spec.level} ({outcome.chosen}) on Val-{MEASURE_PART}"),
            f"submission: {check.path} | {check.rows:,} rows | {check.evaluated_playlists:,} evaluated + "
            f"{check.control_playlists:,} control playlists",
        ]
    )
    return LevelResult(
        spec.level,
        outcome.reports,
        outcome.chosen,
        outcome.weights,
        outcome.recall,
        check,
        frozen.split_id,
        text,
    )


def score_validation(
    settings: Settings,
    dataset: Dataset,
    split: ValidationSplit,
    spec: LevelSpec,
    ctx: Context | None = None,
    generators: list[Generator] | None = None,
) -> ValidationOutcome:
    """Validation candidates, blend (fixed and optionally tuned on Val-A) and Val-B reports.

    ``ctx`` can be passed to reuse a context fitted on the training playlists without validation, and
    ``generators`` to reuse already fitted generators (the ``tune`` command does both).
    """
    ctx = ctx or Context(training_without(dataset, split), dataset.catalog.n_items)
    gens = generators or make_generators(spec.generators, ctx, settings.candidates, resources_of(dataset))
    names = [g.name for g in gens]
    pool = build_candidates(
        gens, split.queries, settings.candidates, (split.hidden_offsets, split.hidden_items)
    )
    recall = candidate_recall(pool, split.queries, split.n_hidden)
    frame = add_zscores(pool.frame, names)
    fallback = fill_order(ctx, dataset.catalog)
    measure = split.parts == MEASURE_PART
    reports: dict[str, ScoreReport] = {}

    def evaluate(column: str) -> ScoreReport:
        top = top_items(frame, column, split.queries.ids, N_RECOMMENDATIONS)
        preds = fill_predictions(top, split.queries, fallback)
        return evaluate_predictions(preds[measure], split.select(measure))

    if "pop" in names:
        reports[POPULARITY] = evaluate(score_col("pop"))
    candidates = {FIXED: spec.weights}
    if spec.tune:
        with timed(log, f"tune blend weights on Val-{TUNE_PART}"):
            candidates[TUNED] = tune_weights(
                frame, split.part(TUNE_PART), names, spec.weights, settings.tuning, settings.seed
            )
    for label, weights in candidates.items():
        apply_blend(frame, weights)
        reports[label] = evaluate(BLEND)
    chosen = max(candidates, key=lambda k: reports[k].score)
    apply_blend(frame, candidates[chosen])
    return ValidationOutcome(reports, chosen, candidates[chosen], names, recall, frame)


def _predict_test(
    settings: Settings, dataset: Dataset, spec: LevelSpec, outcome: ValidationOutcome, folder: Path
) -> SubmissionCheck:
    ctx = Context(dataset.train, dataset.catalog.n_items)
    gens = make_generators(outcome.generators, ctx, settings.candidates, resources_of(dataset))
    pool = build_candidates(gens, dataset.test, settings.candidates)
    frame = apply_blend(add_zscores(pool.frame, outcome.generators), outcome.weights)
    if spec.save_pools:
        cache.save_frame(frame, folder / "cand_test.parquet")
    top = top_items(frame, BLEND, dataset.test.ids, N_RECOMMENDATIONS)
    preds = fill_predictions(top, dataset.test, fill_order(ctx, dataset.catalog))
    stamp = time.strftime("%Y%m%d-%H%M%S")
    path = Path(settings.output.submissions_dir) / f"submission_{spec.level}_{stamp}.csv"
    return write_submission(
        path, dataset.test, preds, dataset.catalog.song_ids, settings.output.include_controls
    )


def _notes(outcome: ValidationOutcome) -> str:
    others = "; ".join(f"{k}={v.score:.4f}" for k, v in outcome.reports.items() if k != outcome.chosen)
    return f"generators={'+'.join(outcome.generators)}; chosen={outcome.chosen}; {others}"
