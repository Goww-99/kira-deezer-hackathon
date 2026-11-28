"""Level 5 ("level 3+"): a ranker trained on an extra test-like split, with pair features -> ``submission_5``.

What changes compared with level 3 (which trains on ~4,000 Val-A playlists):

1. **Ranker training data:** ``plus.ranker_playlists`` training playlists (disjoint from validation) are cut
   exactly like the test (saved in ``<cache_dir>/<profile>/ranker_split/``) and used only to train the
   ranker. Their pools are built and sampled ``plus.chunk_playlists`` at a time.
2. **Pair features** (:mod:`deezer_apc.features.pair_features`): co-occurrence of every candidate with
   every seed (max / mean / share / last seed / lift ...).
3. **RP3beta** generator (``plus.generators``).
4. **Transductive:** with ``plus.transductive`` the seeds of the playlists being scored are added to the
   training matrix (validation + ranker-split seeds for validation, test seeds for the test).

Leakage control: generators for validation and ranker-split pools are fitted on training playlists *minus*
both splits; blend weights are tuned on Val-A; the ranker early-stops on Val-A; everything is measured on
Val-B. The test pool uses generators refitted on all training playlists.
"""

from __future__ import annotations

import gc
import hashlib
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from deezer_apc.candidates.blend import add_zscores, apply_blend, top_items, tune_weights
from deezer_apc.candidates.builder import build_candidates, candidate_recall
from deezer_apc.candidates.context import Context
from deezer_apc.candidates.registry import make_generators
from deezer_apc.config import Settings, ValidationSettings
from deezer_apc.data import cache
from deezer_apc.data.dataset import Dataset
from deezer_apc.data.loader import load_dataset
from deezer_apc.domain.types import (
    BLEND,
    N_RECOMMENDATIONS,
    PART,
    PLAYLIST_ID,
    Playlists,
    ValidationSplit,
    concat_playlists,
)
from deezer_apc.evaluation.metrics import ScoreReport, evaluate_predictions
from deezer_apc.evaluation.reports import compare_reports, format_report, log_experiment
from deezer_apc.features.pair_features import add_pair_features
from deezer_apc.features.ranker_features import add_features, feature_columns
from deezer_apc.logging_utils import get_logger, timed
from deezer_apc.pipelines.blend_level import resources_of
from deezer_apc.pipelines.common import FrozenSplit, fill_order, format_split_table, get_split
from deezer_apc.ranking import catboost_ranker, lgbm
from deezer_apc.ranking.ensemble import rank_average
from deezer_apc.ranking.sampling import sample_training_rows
from deezer_apc.submission.writer import SubmissionCheck, fill_predictions, write_submission
from deezer_apc.validation.split import build_split, train_fingerprint

log = get_logger(__name__)
LEVEL, EXPERIMENT = 5, "5_ranker_plus"
RANKER_SPLIT_DIR = "ranker_split"
LABELS = {"blend": BLEND, "LightGBM": "p_lgbm", "CatBoost": "p_cat", "LightGBM + CatBoost": "p_avg"}


@dataclass(frozen=True)
class Level5Result:
    """Everything a notebook or the CLI needs to display."""

    reports: dict[str, ScoreReport]
    chosen: str
    importance: pd.Series
    candidate_recall: pd.DataFrame
    submission: SubmissionCheck
    split_id: str
    text: str

    @property
    def val_best(self) -> ScoreReport:
        """Val-B report of the model used for the submission."""
        return self.reports[self.chosen]


def run_level5(settings: Settings) -> Level5Result:
    """Run level 5 end to end (validation score + test submission)."""
    with timed(log, "load dataset"):
        dataset = load_dataset(settings)
    frozen = get_split(settings, dataset)
    ranker_split = get_ranker_split(settings, dataset, frozen)
    with timed(log, "fit generators (training minus validation and ranker split)"):
        ctx = Context(
            _fit_playlists(settings, dataset, [frozen.split, ranker_split]), dataset.catalog.n_items
        )
        gens = make_generators(
            list(settings.plus.generators), ctx, settings.candidates, resources_of(dataset)
        )
        names = [g.name for g in gens]
    with timed(log, "validation pool + blend + features"):
        val_frame, weights, recall = _validation_frame(settings, dataset, frozen.split, ctx, gens, names)
    with timed(log, f"ranker split: {len(ranker_split):,} playlists in chunks"):
        train_rows = _ranker_rows(settings, dataset, ranker_split, ctx, gens, names, weights)
    features = feature_columns(val_frame)
    models, stop_note = _train(settings, train_rows, val_frame, features)
    del train_rows
    reports, importance = _compare(settings, dataset, frozen.split, val_frame, models, features, ctx)
    chosen = max(reports, key=lambda k: reports[k].score)
    log_experiment(
        settings.output.experiments_csv,
        level=LEVEL,
        experiment=EXPERIMENT,
        profile=settings.profile,
        split_id=frozen.split_id,
        report=reports[chosen],
        notes=f"chosen={chosen}; ranker_playlists={len(ranker_split)}; "
        + "; ".join(f"{k}={v.score:.4f}" for k, v in reports.items() if k != chosen),
    )
    folder = settings.cache_dir / f"level{LEVEL}"
    cache.save_text(lgbm.model_text(models["lgbm"]), folder / "lgbm.txt")
    cache.save_json({"weights": weights, "generators": names, "features": features}, folder / "meta.json")
    del val_frame, gens, ctx
    gc.collect()
    with timed(log, "test: refit + pool + features + prediction"):
        check = _predict_test(settings, dataset, names, weights, models, features, LABELS[chosen])
    text = "\n\n".join(
        [
            format_split_table(frozen),
            f"ranker split: {len(ranker_split):,} playlists; {stop_note}",
            "Candidate recall (validation):\n" + recall.to_string(),
            f"Val-B comparison (score per scenario):\n{compare_reports(reports)}",
            format_report(reports[chosen], f"Level 5 ({chosen}) on Val-B"),
            "LightGBM feature importance (share of gain):\n" + importance.round(4).to_string(),
            f"submission: {check.path} | {check.rows:,} rows | {check.evaluated_playlists:,} evaluated + "
            f"{check.control_playlists:,} control playlists",
        ]
    )
    return Level5Result(reports, chosen, importance, recall, check, frozen.split_id, text)


def get_ranker_split(settings: Settings, dataset: Dataset, frozen: FrozenSplit) -> ValidationSplit:
    """The extra ranker-training split (built once, reused while data, sizes and validation split match)."""
    p = settings.plus
    folder = settings.cache_dir / RANKER_SPLIT_DIR
    expected = {
        "n": p.ranker_playlists,
        "seed": p.ranker_seed,
        "train": train_fingerprint(dataset.train),
        "validation_split": frozen.split_id,
    }
    loaded = cache.load_split(folder)
    if loaded is not None and {k: loaded[1].get(k) for k in expected} == expected:
        return loaded[0]
    exclude = pd.Index(dataset.train.ids).isin(frozen.split.queries.ids)
    split = build_split(
        dataset.train, ValidationSettings(n_val=p.ranker_playlists, seed=p.ranker_seed), exclude
    )
    split_id = hashlib.md5("\n".join(split.queries.ids).encode("utf-8")).hexdigest()[:10]
    cache.save_split(folder, split, {**expected, "split_id": split_id})
    log.info("ranker split %s: %s playlists", split_id, f"{len(split):,}")
    return split


def _fit_playlists(settings: Settings, dataset: Dataset, held_out: list[ValidationSplit]) -> Playlists:
    """Training playlists minus the held-out splits, plus (transductive) their seeds."""
    ids = np.concatenate([s.queries.ids for s in held_out])
    rest = dataset.train.select(~pd.Index(dataset.train.ids).isin(ids))
    if not settings.plus.transductive:
        return rest
    seeds = [s.queries.select(s.queries.lengths >= settings.data.min_playlist_tracks) for s in held_out]
    return concat_playlists([rest, *seeds])


def _validation_frame(settings, dataset, split: ValidationSplit, ctx, gens, names):
    pool = build_candidates(
        gens, split.queries, settings.candidates, (split.hidden_offsets, split.hidden_items)
    )
    recall = candidate_recall(pool, split.queries, split.n_hidden)
    frame = add_zscores(pool.frame, names)
    with timed(log, "tune blend weights on Val-A"):
        weights = tune_weights(
            frame, split.part("A"), names, settings.level2.weights, settings.tuning, settings.seed
        )
    apply_blend(frame, weights)
    _features(settings, dataset, frame, split.queries, ctx, names)
    frame[PART] = frame[PLAYLIST_ID].map(dict(zip(split.queries.ids, split.parts, strict=True)))
    return frame, weights, recall


def _features(settings, dataset, frame, queries, ctx, names) -> None:
    add_features(frame, queries, names, ctx.pop, dataset.catalog, dataset.collab, dataset.audio)
    add_pair_features(frame, queries, ctx.X, ctx.Xc, ctx.pop, dataset.catalog, settings.plus.pair_max_rows)


def _ranker_rows(settings, dataset, split: ValidationSplit, ctx, gens, names, weights) -> pd.DataFrame:
    """Pools of the ranker split, built chunk by chunk and immediately sampled (bounded memory)."""
    chunk, parts = settings.plus.chunk_playlists, []
    for start in range(0, len(split), chunk):
        part = split.select(np.arange(start, min(start + chunk, len(split))))
        pool = build_candidates(
            gens, part.queries, settings.candidates, (part.hidden_offsets, part.hidden_items), log_every=0
        )
        frame = apply_blend(add_zscores(pool.frame, names), weights)
        _features(settings, dataset, frame, part.queries, ctx, names)
        parts.append(sample_training_rows(frame, settings.ranking.max_neg, settings.seed + start))
        log.info(
            "  ranker split: %s/%s playlists, %s sampled rows so far",
            f"{start + len(part):,}",
            f"{len(split):,}",
            f"{sum(len(p) for p in parts):,}",
        )
    return pd.concat(parts, ignore_index=True)


def _train(settings, train_rows, val_frame, features):
    stop = sample_training_rows(
        val_frame[(val_frame[PART] == "A").to_numpy()], settings.ranking.max_neg, settings.seed + 1
    )
    note = f"ranker rows: {len(train_rows):,} train, {len(stop):,} early-stopping (Val-A)"
    log.info(note)
    models = {
        "lgbm": lgbm.train_lgbm(train_rows, stop, features, settings.ranking, settings.seed),
        "cat": None,
    }
    if settings.plus.use_catboost:
        models["cat"] = catboost_ranker.train_catboost(
            train_rows, stop, features, settings.ranking, settings.seed
        )
    return models, note


def _score(frame: pd.DataFrame, models: dict, features: list[str]) -> None:
    frame["p_lgbm"] = lgbm.predict(models["lgbm"], frame, features)
    if models["cat"] is not None:
        frame["p_cat"] = catboost_ranker.predict(models["cat"], frame, features)
        frame["p_avg"] = rank_average(frame, ["p_lgbm", "p_cat"])


def _compare(settings, dataset, split, frame, models, features, ctx):
    measure = split.parts == "B"
    val_b = split.select(measure)
    rows = frame[(frame[PART] == "B").to_numpy()].copy()
    _score(rows, models, features)
    fallback = fill_order(ctx, dataset.catalog)
    reports = {}
    for label, column in LABELS.items():
        if column in rows:
            top = top_items(rows, column, val_b.queries.ids, N_RECOMMENDATIONS)
            reports[label] = evaluate_predictions(fill_predictions(top, val_b.queries, fallback), val_b)
    return reports, lgbm.importance(models["lgbm"], features, settings.ranking.importance_top)


def _predict_test(settings, dataset, names, weights, models, features, column) -> SubmissionCheck:
    fit_on = dataset.train
    if settings.plus.transductive:
        seeds = dataset.test.select(dataset.test.lengths >= settings.data.min_playlist_tracks)
        fit_on = concat_playlists([dataset.train, seeds])
    ctx = Context(fit_on, dataset.catalog.n_items)
    gens = make_generators(names, ctx, settings.candidates, resources_of(dataset))
    pool = build_candidates(gens, dataset.test, settings.candidates)
    frame = apply_blend(add_zscores(pool.frame, names), weights)
    _features(settings, dataset, frame, dataset.test, ctx, names)
    _score(frame, models, features)
    top = top_items(frame, column, dataset.test.ids, N_RECOMMENDATIONS)
    preds = fill_predictions(top, dataset.test, fill_order(ctx, dataset.catalog))
    path = Path(settings.output.submissions_dir) / f"submission_{LEVEL}_{time.strftime('%Y%m%d-%H%M%S')}.csv"
    return write_submission(
        path, dataset.test, preds, dataset.catalog.song_ids, settings.output.include_controls
    )
