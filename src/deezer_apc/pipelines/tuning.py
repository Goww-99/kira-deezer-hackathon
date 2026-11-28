"""``tune --level 1|2``: try settings one at a time on validation only (no submission).

For each value in ``tuning.level1_params`` / ``tuning.level2_params`` (``{dotted.setting: [values]}``) the
level's validation is re-run with that single change and scored on Val-B, next to the current settings. Every
variant is logged to ``outputs/experiments.csv`` as ``tune<level>:<setting>=<value>``. Only ``candidates.*``,
``level1.*``, ``level2.*`` and ``tuning.*`` can vary (data and split must stay fixed).

Making it affordable at real scale (a full level-2 validation takes ~12 minutes):

* **Generator reuse:** generators are built once for the current settings; a variant rebuilds only the
  generators whose settings it changes (see :data:`GENERATOR_SETTINGS`), e.g. a ``title_k`` variant reuses
  EASE, the kNNs and the embeddings, and an ``ease_lambda`` variant does not re-encode the titles.
* **Subsample:** ``tuning.max_val_playlists`` scores a fixed, seeded subset of the validation playlists
  (generators are still fitted without *all* validation playlists).
* **Weights:** with ``tuning.retune_weights: false`` (default) the blend weights are not searched per variant;
  level 2 uses the weights its last run tuned (``<cache_dir>/<profile>/level2/weights.json``, same split),
  level 1 its configured weights. ``true`` re-tunes them on Val-A for every variant (slower, fairer when a
  variant changes the generators a lot).
"""

from __future__ import annotations

import json
from dataclasses import dataclass, replace

import numpy as np

from deezer_apc.candidates.base import Generator
from deezer_apc.candidates.context import Context
from deezer_apc.candidates.registry import make_generators
from deezer_apc.config import CandidateSettings, ConfigError, Settings, with_overrides
from deezer_apc.data import cache
from deezer_apc.data.loader import load_dataset
from deezer_apc.domain.types import PART, ValidationSplit
from deezer_apc.evaluation.metrics import ScoreReport, recall_at_k
from deezer_apc.evaluation.reports import compare_reports, log_experiment
from deezer_apc.logging_utils import get_logger, timed
from deezer_apc.pipelines.blend_level import LevelSpec, resources_of, score_validation
from deezer_apc.pipelines.common import fill_order, get_split, training_without
from deezer_apc.pipelines.level1_baseline import level1_spec
from deezer_apc.pipelines.level2_ensemble import level2_spec

log = get_logger(__name__)
TUNABLE_SECTIONS = ("candidates.", "level1.", "level2.", "tuning.")
BASELINE = "current settings"
WEIGHTS_SOURCE_LEVEL = 2

GENERATOR_SETTINGS: dict[str, tuple[str, ...]] = {
    "pop": (),
    "title": ("title_smoothing",),
    "title_enc": (
        "title_model",
        "title_k",
        "title_min_sim",
        "title_smoothing",
        "title_track_cap",
        "title_sim_power",
    ),
    "cooc": ("cooc_a", "cooc_b", "cooc_c", "knn_max_rows"),
    "item_knn": ("item_knn_beta", "knn_max_rows"),
    "user_knn": ("user_knn_beta", "knn_max_rows"),
    "ease": ("ease_top", "ease_lambda"),
    "emb": ("emb_top", "emb_recency_min"),
    "audio": ("emb_top", "emb_recency_min"),
    "artist": ("artist_top",),
    "rp3": ("rp3_alpha", "rp3_beta", "knn_max_rows"),
    "svd": ("svd_top", "svd_factors", "svd_iter"),
}
"""Candidate settings each generator depends on (unknown generators depend on all of them)."""


@dataclass(frozen=True)
class TuningResult:
    """Val-B report per variant, best first, and a printable table."""

    reports: dict[str, ScoreReport]
    text: str


RANKER_LEVELS = (3, 5)
RECALL_KS = (50, 100, 200)
RANKER_SECTIONS = ("ranking.",)
SEQUENCE_LEVEL = 4
SEQUENCE_SECTIONS = ("sequence.", "ranking.")


def params_for(settings: Settings, level: int) -> dict[str, list]:
    """The grid of the level: ``tuning.level<level>_params``."""
    return getattr(settings.tuning, f"level{level}_params")


def variants(settings: Settings, level: int) -> list[tuple[str, list[str]]]:
    """``[(label, overrides)]``: the current settings first, then one change at a time."""
    out = [(BASELINE, [])]
    if level == SEQUENCE_LEVEL:
        allowed = SEQUENCE_SECTIONS
    else:
        allowed = RANKER_SECTIONS if level in RANKER_LEVELS else TUNABLE_SECTIONS
    for key, values in params_for(settings, level).items():
        if not key.startswith(allowed) or (level == 5 and key == "ranking.max_neg"):
            raise ConfigError(
                f"tuning.level{level}_params: '{key}' cannot be tuned (allowed: {', '.join(allowed)}*"
                + (
                    ", except ranking.max_neg: the level-5 training rows are already sampled)"
                    if level == 5
                    else ")"
                )
            )
        for value in values:
            text = value if isinstance(value, str) else json.dumps(value)  # null / true / 0.5 round-trip
            out.append((f"{key}={text}", [f"{key}={text}"]))
    return out


def generator_key(name: str, candidates: CandidateSettings) -> tuple:
    """What a generator's fit depends on: two equal keys give interchangeable generators."""
    fields = GENERATOR_SETTINGS.get(name)
    if fields is None:
        return (name, tuple(sorted(candidates.__dict__.items())))
    return (name, tuple(getattr(candidates, f) for f in fields))


def run_tuning(settings: Settings, level: int) -> TuningResult:
    """Score every variant of the level's grid on Val-B (validation only, no submission)."""
    if level in RANKER_LEVELS:
        return run_ranker_tuning(settings, level)
    if level == SEQUENCE_LEVEL:
        return run_sequence_tuning(settings)
    spec_of = {1: level1_spec, 2: level2_spec}[level]
    dataset = load_dataset(settings)
    frozen = get_split(settings, dataset)
    ctx = Context(training_without(dataset, frozen.split), dataset.catalog.n_items)
    split = _subsample(frozen.split, settings)
    resources = resources_of(dataset)
    base_spec = spec_of(settings)
    reused = {
        generator_key(g.name, settings.candidates): g
        for g in make_generators(base_spec.generators, ctx, settings.candidates, resources)
    }
    weights_note = _weights_note(settings, level, frozen.split_id)
    reports: dict[str, ScoreReport] = {}
    for label, overrides in variants(settings, level):
        variant = with_overrides(settings, overrides)
        spec = _spec(spec_of(variant), variant, level, frozen.split_id)
        gens = _generators(spec, variant, ctx, resources, reused)
        with timed(log, f"tune level {level}: {label}"):
            outcome = score_validation(variant, dataset, split, spec, ctx=ctx, generators=gens)
        reports[label] = outcome.best
        log_experiment(
            settings.output.experiments_csv,
            level=level,
            experiment=f"tune{level}:{label}",
            profile=settings.profile,
            split_id=frozen.split_id,
            report=outcome.best,
            notes=f"chosen={outcome.chosen}; playlists={len(split)}; {weights_note}",
        )
    ranked = dict(sorted(reports.items(), key=lambda kv: -kv[1].score))
    best = next(iter(ranked))
    text = (
        f"Tuning level {level} on Val-B ({len(ranked)} variants, {int((split.parts == 'B').sum()):,} Val-B "
        f"playlists, {weights_note}), best first:\n{compare_reports(ranked)}\n\n"
        f"best: {best}. To keep it, put it in your preset YAML (one change at a time, then re-run the level)."
    )
    return TuningResult(ranked, text)


def _subsample(split: ValidationSplit, settings: Settings) -> ValidationSplit:
    limit = settings.tuning.max_val_playlists
    if not limit or len(split) <= limit:
        return split
    rng = np.random.default_rng(settings.validation.seed)
    log.info("tuning on a fixed subsample of %s / %s validation playlists", f"{limit:,}", f"{len(split):,}")
    return split.select(np.sort(rng.choice(len(split), limit, replace=False)))


def _saved_weights(settings: Settings, split_id: str) -> dict | None:
    folder = settings.cache_dir / f"level{WEIGHTS_SOURCE_LEVEL}"
    if not (folder / "weights.json").exists() or not (folder / "meta.json").exists():
        return None
    if cache.load_json(folder / "meta.json").get("split_id") != split_id:
        return None
    return cache.load_json(folder / "weights.json")


def _spec(spec: LevelSpec, settings: Settings, level: int, split_id: str) -> LevelSpec:
    if settings.tuning.retune_weights:
        return replace(spec, tune=True, save_pools=False)
    weights = _saved_weights(settings, split_id) if level == WEIGHTS_SOURCE_LEVEL else None
    return replace(spec, tune=False, save_pools=False, weights=weights or spec.weights)


def _weights_note(settings: Settings, level: int, split_id: str) -> str:
    if settings.tuning.retune_weights:
        return "weights re-tuned per variant"
    if level == WEIGHTS_SOURCE_LEVEL and _saved_weights(settings, split_id) is not None:
        return "weights from the last level-2 run"
    return "configured weights"


def _generators(
    spec: LevelSpec, settings: Settings, ctx: Context, resources, reused: dict[tuple, Generator]
) -> list[Generator]:
    """Reuse generators whose settings did not change; build the others (not cached: they can be big)."""
    out = []
    for name in spec.generators:
        gen = reused.get(generator_key(name, settings.candidates))
        if gen is None:
            out += make_generators([name], ctx, settings.candidates, resources)
        else:
            out.append(gen)
    return out


def run_ranker_tuning(settings: Settings, level: int) -> TuningResult:
    """``tune --level 3|5``: retrain the rankers per ``ranking.*`` variant on fixed features.

    Level 3 computes the features of the level-2 validation pool once (Val-A sampling is redone per variant,
    so ``max_neg`` / ``stop_fraction`` can vary); level 5 loads the frames of the last ``run --level 5`` and
    makes the per-scenario choice on the same Val-A half as that run (:func:`val_a_halves`).
    CatBoost is retrained only when a variant changes its inputs. Reported per variant: the best of
    blend / LightGBM / CatBoost / average (/ per-scenario choice) on Val-B.
    """
    from deezer_apc.pipelines import ranker_common as rc
    from deezer_apc.pipelines.level3_ranker import SOURCE_LEVEL, check_pools, holdout_rows, ranker_data
    from deezer_apc.pipelines.level5_plus import (
        SASREC_COLUMNS,
        MissingArtifactsError,
        SASRecPlus,
        get_ranker_split,
        load_artifacts,
        plus_ranking,
        val_a_halves,
    )
    from deezer_apc.ranking.sampling import sample_training_rows

    # tune variants stay comparable and fast: no zoo, one CatBoost model (the final run adds them)
    settings = replace(settings, ranking=replace(settings.ranking, zoo=[], catboost_bag=1))
    dataset = load_dataset(settings)
    frozen = get_split(settings, dataset)
    split = frozen.split
    if level == 3:
        generators = check_pools(settings.cache_dir / f"level{SOURCE_LEVEL}", frozen.split_id)
        pop_val = np.bincount(training_without(dataset, split).items, minlength=dataset.catalog.n_items)
        data = ranker_data(
            settings, dataset, split, generators, pop_val, settings.cache_dir / f"level{SOURCE_LEVEL}"
        )
        frame, features = data.frame, data.features
    else:
        settings = plus_ranking(settings)
        ranker_split = get_ranker_split(settings, dataset, frozen)
        art = load_artifacts(settings, frozen, ranker_split)
        if art is None:
            raise MissingArtifactsError(
                "tune --level 5 needs the feature frames of `run --level 5` (same settings)"
            )
        frame, features, pop_val = art.val_frame, art.features, art.pop_val
        if settings.plus.sasrec_features:
            sasrec = SASRecPlus(settings, dataset, frozen, ranker_split)
            sasrec.add(frame, split.queries)
            sasrec.add(art.train_rows, ranker_split.queries)
            features = [*features, *SASREC_COLUMNS]
        # same choice half as run --level 5 (the blend was tuned on the other half); max_neg is fixed at
        # level 5, so the early-stopping rows are the same for every variant: sample them once
        holdout_a = val_a_halves(split, settings.seed)[1]
        stop_a = sample_training_rows(
            frame[(frame[PART] == "A").to_numpy()], settings.ranking.max_neg, settings.seed + 1
        )
    fallback = fill_order(pop_val, dataset.catalog)
    cats: dict[tuple, object] = {}
    reports: dict[str, ScoreReport] = {}
    winners: dict[str, str] = {}
    recall_tables: dict = {}
    val_b = split.select(split.parts == "B")
    for label, overrides in variants(settings, level):
        variant = with_overrides(settings, overrides)
        if level == 5:
            variant = plus_ranking(variant)
            train, stop, holdout = art.train_rows, stop_a, holdout_a
        else:
            train, stop, holdout = holdout_rows(variant, frame, split)
        r = variant.ranking
        cat_key = (
            r.use_catboost,
            r.max_neg,
            r.stop_fraction,
            r.catboost_iterations,
            r.catboost_depth,
            r.catboost_learning_rate,
            r.catboost_loss,
            r.catboost_metric,
            r.early_stopping_rounds,
        )
        with timed(log, f"tune level {level}: {label}"):
            models = rc.train_models(variant, train, stop, features, cat=cats.get(cat_key))
            cats[cat_key] = models.cat
            by_label, _, b_rows = rc.assess_rows(variant, frame, split, holdout, models, features, fallback)
        best = max(by_label, key=lambda k: by_label[k].score)
        reports[label] = by_label[best]
        chosen = by_label[best]
        winners[label] = (
            f"{best}  [NDCG {chosen.ndcg:.4f}, Recall {chosen.recall:.4f}]  ("
            + ", ".join(f"{k} {v.score:.4f}" for k, v in by_label.items())
            + ")"
        )
        recall_tables[label] = recall_at_k(b_rows, rc.column_of(best), val_b, RECALL_KS)
        del b_rows
        log_experiment(
            settings.output.experiments_csv,
            level=level,
            experiment=f"tune{level}:{label}",
            profile=settings.profile,
            split_id=frozen.split_id,
            report=by_label[best],
            notes=f"best model={best}; "
            + "; ".join(f"{k}={v.score:.4f}" for k, v in by_label.items() if k != best),
        )
    ranked = dict(sorted(reports.items(), key=lambda kv: -kv[1].score))
    top = next(iter(ranked))
    lines = "\n".join(f"  {k}: {winners[k]}" for k in ranked)
    recall_lines = "\n".join(
        f"  {k}: " + "  ".join(f"{c} {v:.4f}" for c, v in recall_tables[k].loc["overall"].items())
        for k in ranked
    )
    text = (
        f"Tuning level {level} rankers on Val-B ({len(ranked)} variants, full Val-B), best first "
        f"(each row = best of blend / LightGBM / CatBoost / average):\n{compare_reports(ranked)}\n\n"
        f"model behind each row:\n{lines}\n\n"
        f"Recall@k on Val-B (ranks 51..k = near misses; pool = ceiling):\n{recall_lines}\n\n"
        f"Recall@k per scenario, best variant ({top}):\n{recall_tables[top].round(4).to_string()}\n\n"
        f"best: {top}. To keep it, put it in your preset YAML, then `run --level {level}` "
        + ("(reuses the saved features: minutes)." if level == 5 else "(~3 min).")
    )
    return TuningResult(ranked, text)


def run_sequence_tuning(settings: Settings) -> TuningResult:
    """``tune --level 4``: one SASRec configuration per variant, scored through the level-3 rankers on Val-B.

    The level-3 features of the level-2 validation pool are computed once. Per variant: SASRec is trained (or
    loaded: one saved file per configuration, so the final ``run --level 4`` reuses the winner), its features
    are added to a copy of the frame and the rankers are retrained. Each row reports the best of blend /
    LightGBM / CatBoost / average on the full Val-B; "SASRec alone" (its own top 50) is listed below.
    """
    from deezer_apc.features.ranker_features import feature_columns
    from deezer_apc.pipelines import ranker_common as rc
    from deezer_apc.pipelines.level3_ranker import SOURCE_LEVEL, check_pools, holdout_rows, ranker_data
    from deezer_apc.pipelines.level4_sequence import SASRecFeatures

    dataset = load_dataset(settings)
    frozen = get_split(settings, dataset)
    split = frozen.split
    source = settings.cache_dir / f"level{SOURCE_LEVEL}"
    generators = check_pools(source, frozen.split_id)
    pop_val = np.bincount(training_without(dataset, split).items, minlength=dataset.catalog.n_items)
    base = ranker_data(settings, dataset, split, generators, pop_val, source).frame
    fallback = fill_order(pop_val, dataset.catalog)
    reports: dict[str, ScoreReport] = {}
    notes: dict[str, str] = {}
    for label, overrides in variants(settings, SEQUENCE_LEVEL):
        variant = with_overrides(settings, overrides)
        variant = replace(variant, sequence=replace(variant.sequence, refit_full=False))  # no test model here
        with timed(log, f"tune level 4: {label}"):
            sasrec = SASRecFeatures()
            sasrec.prepare(variant, dataset, split)
            frame = base.copy()
            sasrec.add(frame, split.queries, "val")
            features = feature_columns(frame)
            train, stop, holdout = holdout_rows(variant, frame, split)
            models = rc.train_models(variant, train, stop, features)
            by_label, _ = rc.assess(variant, frame, split, holdout, models, features, fallback)
            del frame
        best = max(by_label, key=lambda k: by_label[k].score)
        reports[label] = by_label[best]
        per_model = ", ".join(f"{k} {v.score:.4f}" for k, v in by_label.items())
        notes[label] = f"{best}; SASRec alone {sasrec.sanity.score:.4f}  ({per_model})"
        log_experiment(
            settings.output.experiments_csv,
            level=SEQUENCE_LEVEL,
            experiment=f"tune4:{label}",
            profile=settings.profile,
            split_id=frozen.split_id,
            report=by_label[best],
            notes=f"best model={best}; SASRec alone={sasrec.sanity.score:.4f}",
        )
    ranked = dict(sorted(reports.items(), key=lambda kv: -kv[1].score))
    top = next(iter(ranked))
    lines = "\n".join(f"  {k}: {notes[k]}" for k in ranked)
    text = (
        f"Tuning level 4 (SASRec) on Val-B ({len(ranked)} variants, full Val-B), best first "
        f"(each row = best ranker with that SASRec):\n{compare_reports(ranked)}\n\n"
        f"model behind each row; SASRec alone (Val-B):\n{lines}\n\n"
        f"best: {top}. To keep it, put it in your preset YAML, then `run --level 4` (reuses that SASRec)."
    )
    return TuningResult(ranked, text)
