"""``tune`` command: try candidate settings one at a time on validation only (no submission).

For each value in ``tuning.params`` (``{dotted.setting: [values]}``) the level's validation is re-run with
that single change (generators refitted, weights re-tuned on Val-A if the level tunes them) and scored on
Val-B. Every variant is logged to ``outputs/experiments.csv`` as ``tune<level>:<setting>=<value>``. Only
``candidates.*``, ``level1.*``, ``level2.*`` and ``tuning.*`` can vary (data and split must stay fixed).
"""

from __future__ import annotations

import json
from dataclasses import dataclass

from deezer_apc.candidates.context import Context
from deezer_apc.config import ConfigError, Settings, with_overrides
from deezer_apc.data.loader import load_dataset
from deezer_apc.evaluation.metrics import ScoreReport
from deezer_apc.evaluation.reports import compare_reports, log_experiment
from deezer_apc.logging_utils import get_logger, timed
from deezer_apc.pipelines.blend_level import LevelSpec, score_validation
from deezer_apc.pipelines.common import get_split, training_without
from deezer_apc.pipelines.level1_baseline import level1_spec
from deezer_apc.pipelines.level2_ensemble import level2_spec

log = get_logger(__name__)
TUNABLE_SECTIONS = ("candidates.", "level1.", "level2.", "tuning.")
BASELINE = "current settings"


@dataclass(frozen=True)
class TuningResult:
    """Val-B report per variant, best first, and a printable table."""

    reports: dict[str, ScoreReport]
    text: str


def variants(settings: Settings) -> list[tuple[str, list[str]]]:
    """``[(label, overrides)]``: the current settings first, then one change at a time."""
    out = [(BASELINE, [])]
    for key, values in settings.tuning.params.items():
        if not key.startswith(TUNABLE_SECTIONS):
            raise ConfigError(
                f"tuning.params: '{key}' cannot be tuned (allowed: {', '.join(TUNABLE_SECTIONS)}*)"
            )
        for value in values:
            text = value if isinstance(value, str) else json.dumps(value)  # null / true / 0.5 round-trip
            out.append((f"{key}={text}", [f"{key}={text}"]))
    return out


def run_tuning(settings: Settings, level: int) -> TuningResult:
    """Score every variant of ``tuning.params`` for level 1 or 2 on Val-B."""
    spec_of = {1: level1_spec, 2: level2_spec}[level]
    dataset = load_dataset(settings)
    frozen = get_split(settings, dataset)
    ctx = Context(training_without(dataset, frozen.split), dataset.catalog.n_items)
    reports: dict[str, ScoreReport] = {}
    for label, overrides in variants(settings):
        variant = with_overrides(settings, overrides)
        spec: LevelSpec = spec_of(variant)
        with timed(log, f"tune level {level}: {label}"):
            outcome = score_validation(variant, dataset, frozen.split, spec, ctx=ctx)
        reports[label] = outcome.best
        log_experiment(
            settings.output.experiments_csv,
            level=level,
            experiment=f"tune{level}:{label}",
            profile=settings.profile,
            split_id=frozen.split_id,
            report=outcome.best,
            notes=f"chosen={outcome.chosen}",
        )
    ranked = dict(sorted(reports.items(), key=lambda kv: -kv[1].score))
    best = next(iter(ranked))
    text = (
        f"Tuning level {level} on Val-B ({len(ranked)} variants, best first):\n{compare_reports(ranked)}\n\n"
        f"best: {best}. To keep it, put it in your preset YAML (one change at a time, then re-run)."
    )
    return TuningResult(ranked, text)
