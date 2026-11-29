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
both splits; the ranker early-stops on Val-A; everything is measured on Val-B. Val-A is split in two halves
(:func:`val_a_halves`): blend weights are tuned on the first, the optional per-scenario model choice is made
on the second, which the blend never saw (otherwise the choice would favour the blend). The test pool uses
generators refitted on all training playlists.

SASRec features (``plus.sasrec_features``): a SASRec trained on training playlists *minus* validation and
ranker split (otherwise the ranker's training rows would get an over-confident score) scores every row of the
saved frames at run time: ``s_sasrec`` (dot product) and ``c_sasrec`` (cosine), both independent of the
candidate pool. No frame rebuild; the model is saved as ``level5/sasrec_plus_<hash>.pt``.

Saved feature frames (``<cache_dir>/<profile>/level5/``): ``val_frame.parquet``, ``train_rows.parquet``,
``test_frame.parquet``, ``pop.npz`` (``val``, ``full`` training popularity) and ``artifacts.json``
(fingerprint, blend weights, generators, feature list, candidate recall). A later run whose generators,
candidate / plus settings, split and ``ranking.max_neg`` are unchanged reuses them and only retrains the
ranker (minutes instead of hours), e.g. after ``tune --level 5``.
"""

from __future__ import annotations

import gc
import hashlib
import json
from dataclasses import dataclass, replace
from typing import Any

import numpy as np
import pandas as pd

from deezer_apc.candidates.blend import add_zscores, apply_blend, tune_weights
from deezer_apc.candidates.builder import build_candidates, candidate_recall
from deezer_apc.candidates.context import Context
from deezer_apc.candidates.registry import make_generators
from deezer_apc.config import Settings, ValidationSettings
from deezer_apc.data import cache
from deezer_apc.data.dataset import Dataset
from deezer_apc.data.loader import load_dataset
from deezer_apc.domain.types import PART, PLAYLIST_ID, Playlists, ValidationSplit, concat_playlists
from deezer_apc.evaluation.metrics import ScoreReport
from deezer_apc.evaluation.reports import (
    champion_verdict,
    compare_reports,
    format_report,
    log_experiment,
    previous_best,
)
from deezer_apc.features.artist_features import add_artist_features
from deezer_apc.features.late_features import LATE_COLUMNS, LateFeatures
from deezer_apc.features.pair_features import add_pair_features
from deezer_apc.features.ranker_features import add_features, feature_columns
from deezer_apc.logging_utils import get_logger, timed
from deezer_apc.pipelines import ranker_common as rc
from deezer_apc.pipelines.blend_exports import export_ranks
from deezer_apc.pipelines.blend_level import resources_of
from deezer_apc.pipelines.common import FrozenSplit, fill_order, format_split_table, get_split
from deezer_apc.pipelines.level3_ranker import write_ranked
from deezer_apc.pipelines.stage2 import Stage2Fit, fit_stage2
from deezer_apc.ranking import lgbm
from deezer_apc.ranking.sampling import HARD_NEG, sample_training_rows, without_hard_negatives
from deezer_apc.submission.writer import SubmissionCheck
from deezer_apc.validation.split import build_split, train_fingerprint

log = get_logger(__name__)
LEVEL, EXPERIMENT = 5, "5_ranker_plus"
RANKER_SPLIT_DIR = "ranker_split"
ARTIFACTS_FORMAT = 2  # 2: blend weights tuned on half of Val-A
CHOICE_SEED_OFFSET = 11


class MissingArtifactsError(RuntimeError):
    """``tune --level 5`` needs the feature frames of a previous ``run --level 5``."""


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


@dataclass
class Artifacts:
    """Saved level-5 feature frames and their metadata."""

    val_frame: pd.DataFrame
    train_rows: pd.DataFrame
    pop_val: np.ndarray
    pop_full: np.ndarray
    meta: dict[str, Any]

    @property
    def features(self) -> list[str]:
        """Model input columns."""
        return list(self.meta["features"])


def plus_ranking(settings: Settings) -> Settings:
    """Level-5 settings: CatBoost follows ``plus.use_catboost`` (slow on millions of rows)."""
    return replace(settings, ranking=replace(settings.ranking, use_catboost=settings.plus.use_catboost))


def run_level5(settings: Settings) -> Level5Result:
    """Run level 5 end to end (reuses saved feature frames when they still match the settings)."""
    settings = plus_ranking(settings)
    with timed(log, "load dataset"):
        dataset = load_dataset(settings)
    frozen = get_split(settings, dataset)
    ranker_split = get_ranker_split(settings, dataset, frozen)
    art = load_artifacts(settings, frozen, ranker_split)
    if art is None:
        build_artifacts(settings, dataset, frozen, ranker_split)
        art = load_artifacts(settings, frozen, ranker_split)
    else:
        log.info("level 5: reusing saved feature frames (only the ranker is retrained)")
    sasrec = SASRecPlus(settings, dataset, frozen, ranker_split) if settings.plus.sasrec_features else None
    features = art.features
    if sasrec is not None:
        with timed(log, "SASRec features on the saved frames"):
            sasrec.add(art.val_frame, frozen.split.queries)
            sasrec.add(art.train_rows, ranker_split.queries)
        features = [*features, *SASREC_COLUMNS]
    if settings.plus.late_features:
        with timed(log, "late features on the saved frames (context without validation + ranker split)"):
            late = late_features(
                settings, dataset, _fit_playlists(settings, dataset, [frozen.split, ranker_split])
            )
            late.add(art.val_frame, frozen.split.queries)
            late.add(art.train_rows, ranker_split.queries)
            del late
            gc.collect()
        features = [*features, *(c for c in LATE_COLUMNS if c not in features)]  # art_aff may exist
    test_frame = None
    if (
        settings.plus.late_features
    ):  # test columns BEFORE training: a failure costs minutes, not the whole run
        with timed(log, "late features on the test frame (full training context)"):
            test_frame = cache.load_frame(level5_dir(settings) / "test_frame.parquet")
            if sasrec is not None:
                sasrec.add(test_frame, dataset.test)
            late_features(settings, dataset, _test_fit_playlists(settings, dataset)).add(
                test_frame, dataset.test
            )
            gc.collect()
    holdout = val_a_halves(frozen.split, settings.seed)[1]
    stop = stop_rows(settings, art.val_frame)
    train_rows = ranker_rows(settings, art.train_rows)
    if settings.ranking.use_hard_neg and HARD_NEG not in art.train_rows:
        log.warning(
            "ranking.use_hard_neg: these frames have no hard negatives (build with plus.hard_neg > 0)"
        )
    with timed(log, "train rankers"):
        models = rc.train_models(settings, train_rows, stop, features)
    fallback = fill_order(art.pop_val, dataset.catalog)
    s2: Stage2Fit | None = None
    if settings.ranking.s2_enable:
        reports, choice, b_rows, h_rows, s2 = _assess_with_stage2(
            settings, art, frozen.split, models, features, fallback, dataset
        )
    else:
        reports, choice, b_rows = rc.assess_rows(
            settings, art.val_frame, frozen.split, holdout, models, features, fallback
        )
        h_rows = None
    importance = lgbm.importance(models.lgbm[0], features, settings.ranking.importance_top)
    chosen = max(reports, key=lambda k: reports[k].score)
    previous = previous_best(settings.output.experiments_csv, settings.profile, frozen.split_id, (LEVEL, 6))
    log_experiment(
        settings.output.experiments_csv,
        level=LEVEL,
        experiment=EXPERIMENT,
        profile=settings.profile,
        split_id=frozen.split_id,
        report=reports[chosen],
        notes=f"chosen={chosen}; ranker_rows={len(art.train_rows)}; "
        + "; ".join(f"{k}={v.score:.4f}" for k, v in reports.items() if k != chosen)
        + (f"; s2 K={s2.k} alpha={s2.alpha} oofA {s2.oof[1.0]:.4f}->{s2.oof[s2.alpha]:.4f}" if s2 else ""),
    )
    cache.save_text(lgbm.model_text(models.lgbm[0]), level5_dir(settings) / "lgbm.txt")
    recall = pd.DataFrame(art.meta["recall"])
    if h_rows is None:
        h_rows = art.val_frame[art.val_frame[PLAYLIST_ID].isin(holdout).to_numpy()].copy()
        rc.score(h_rows, models, features)
    val_rows = pd.concat([h_rows, b_rows], ignore_index=True)
    val_column = rc.apply_choice(val_rows, chosen, choice)
    del h_rows, b_rows
    n_train = len(art.train_rows)
    del art.val_frame, art.train_rows
    gc.collect()
    with timed(log, "test: prediction + submission"):
        if test_frame is None:  # without late features: load + SASRec columns here, as before
            test_frame = cache.load_frame(level5_dir(settings) / "test_frame.parquet")
            if sasrec is not None:
                sasrec.add(test_frame, dataset.test)
        rc.score(test_frame, models, features)
        if s2 is not None:
            s2.apply(test_frame, dataset.catalog.artist, dataset.catalog.album)
        column = rc.apply_choice(test_frame, chosen, choice)
        check = write_ranked(settings, test_frame, column, dataset, art.pop_full, LEVEL)
        exported = export_ranks(
            settings,
            frozen.split_id,
            val_rows,
            test_frame,
            val_column,
            dataset.catalog.song_ids,
            holdout,
            reports[chosen].score,
        )
    verdict = champion_verdict(
        reports[chosen].score, previous, settings.output.champion_margin, str(check.path)
    )
    log.info("%s", verdict)
    zoo = [f"  zoo{i}: {desc}" for i, (desc, _) in enumerate(models.zoo)]
    text = "\n\n".join(
        [
            format_split_table(frozen),
            f"ranker split: {len(ranker_split):,} playlists, {n_train:,} sampled training rows",
            "Candidate recall (validation):\n" + recall.to_string(),
            f"Val-B comparison (score per scenario):\n{compare_reports(reports)}",
            *([f"per-scenario choice (made on Val-A): {choice}"] if choice else []),
            *([s2.summary] if s2 else []),
            format_report(reports[chosen], f"Level 5 ({chosen}) on Val-B"),
            "LightGBM feature importance (share of gain):\n" + importance.round(4).to_string(),
            f"submission: {check.path} | {check.rows:,} rows | {check.evaluated_playlists:,} evaluated + "
            f"{check.control_playlists:,} control playlists",
            *(["model zoo:\n" + "\n".join(zoo)] if zoo else []),
            f"rank export (for `blend`): {exported}",
            verdict,
        ]
    )
    return Level5Result(reports, chosen, importance, recall, check, frozen.split_id, text)


def _assess_with_stage2(
    settings: Settings,
    art: Artifacts,
    split: ValidationSplit,
    models: rc.Models,
    features: list[str],
    fallback: np.ndarray,
    dataset: Dataset,
) -> tuple[dict[str, ScoreReport], dict[str, str] | None, pd.DataFrame, pd.DataFrame, Stage2Fit]:
    """Score Val-A (both halves) and Val-B once, cross-fit stage 2 on Val-A, add ``p_s2`` everywhere, report.

    Returns ``(Val-B reports, choice, Val-B rows, half-2 rows, stage-2 fit)``; the half-2 rows (out-of-fold
    ``p_s2``) are the per-scenario-choice hold-out and go into the rank export, as without stage 2.
    ``art.val_frame`` is emptied (its rows live on in the copies) to keep the peak memory as before.
    """
    halves = val_a_halves(split, settings.seed)
    val_frame = art.val_frame
    pid = val_frame[PLAYLIST_ID]
    val_b_ids = set(split.queries.ids[split.parts == "B"])
    with timed(log, "stage 2: score Val-A + Val-B"):
        b_rows = val_frame[pid.isin(val_b_ids).to_numpy()].copy()
        rc.score(b_rows, models, features)
        h = [val_frame[pid.isin(ids).to_numpy()].copy() for ids in halves]
        for rows in h:
            rc.score(rows, models, features)
    art.val_frame = val_frame.iloc[:0]  # every validation row is now in a copy: free the full frame
    del val_frame, pid
    gc.collect()
    n_hidden = pd.Series(split.n_hidden, index=split.queries.ids)
    catalog = dataset.catalog
    with timed(log, "stage 2: cross-fit on Val-A"):
        fit = fit_stage2(
            settings.ranking,
            settings.seed,
            (h[0], h[1]),
            features,
            n_hidden,
            val_b_ids,
            catalog.artist,
            catalog.album,
        )
    h1 = h.pop(0)
    del h1
    gc.collect()
    fit.apply(b_rows, catalog.artist, catalog.album)
    reports, choice = rc.assess_scored(settings, h[0], b_rows, split, halves[1], fallback)
    return reports, choice, b_rows, h[0], fit


def ranker_rows(settings: Settings, train_rows: pd.DataFrame) -> pd.DataFrame:
    """Training rows for this run: the flagged hard negatives only with ``ranking.use_hard_neg``."""
    if settings.ranking.use_hard_neg:
        return train_rows
    return without_hard_negatives(train_rows)


def stop_rows(settings: Settings, val_frame: pd.DataFrame) -> pd.DataFrame:
    """Early-stopping rows sampled from Val-A, with hard negatives when the training rows have them."""
    hard = settings.plus.hard_neg if settings.ranking.use_hard_neg else 0
    a_rows = val_frame[(val_frame[PART] == "A").to_numpy()]
    return sample_training_rows(a_rows, settings.ranking.max_neg, settings.seed + 1, hard)


def level5_dir(settings: Settings):
    """``<cache_dir>/<profile>/level5<plus.tag>``: separate folders for level-5 variants (e.g. ``_planb``)."""
    return settings.cache_dir / f"level{LEVEL}{settings.plus.tag}"


def val_a_halves(split: ValidationSplit, seed: int) -> tuple[set, set]:
    """Seeded halves of the Val-A playlists: ``(blend-tuning ids, per-scenario-choice ids)``."""
    a_ids = split.queries.ids[split.parts == "A"]
    order = np.random.default_rng(seed + CHOICE_SEED_OFFSET).permutation(len(a_ids))
    half = len(a_ids) // 2
    return set(a_ids[order[:half]]), set(a_ids[order[half:]])


SASREC_COLUMNS = ("s_sasrec", "c_sasrec")


class SASRecPlus:
    """SASRec trained without validation and ranker-split playlists; adds pool-independent scores."""

    def __init__(
        self, settings: Settings, dataset: Dataset, frozen: FrozenSplit, ranker_split: ValidationSplit
    ):
        from deezer_apc.pipelines.level4_sequence import fit_or_load

        ids = np.concatenate([frozen.split.queries.ids, ranker_split.queries.ids])
        train = dataset.train.select(~pd.Index(dataset.train.ids).isin(ids))
        ranker_id = hashlib.md5("\n".join(ranker_split.queries.ids).encode("utf-8")).hexdigest()[:10]
        meta = {"split_id": frozen.split_id, "ranker": ranker_id, "train": "minus val + ranker split"}
        folder = level5_dir(settings)
        self.settings = settings
        self.model = fit_or_load(settings, dataset, train, folder, "sasrec_plus", meta)

    def add(self, frame: pd.DataFrame, queries: Playlists) -> None:
        """Add ``s_sasrec`` and ``c_sasrec`` to every row of ``frame`` (rows of ``queries``' playlists)."""
        s = self.settings.sequence
        vectors, ok = self.model.playlist_vectors(queries, s.infer_batch)
        rows = pd.Index(queries.ids).get_indexer(frame[PLAYLIST_ID].to_numpy())
        if (rows < 0).any():
            raise ValueError("frame contains playlists that are not in the queries")
        dot, cos = self.model.score_pairs_with_cosine(
            vectors, ok, rows, frame["item"].to_numpy(), s.score_chunk_rows
        )
        frame[SASREC_COLUMNS[0]], frame[SASREC_COLUMNS[1]] = dot, cos
        log.info(
            "SASRec level-5 features: %.1f%% of %s rows scored",
            100 * float(np.isfinite(dot).mean()),
            f"{len(frame):,}",
        )


def get_ranker_split(settings: Settings, dataset: Dataset, frozen: FrozenSplit) -> ValidationSplit:
    """The extra ranker-training split (built once, reused while data, sizes and validation split match).

    Saved per ``plus.tag`` (``ranker_split<tag>/``), so variants with other sizes / seeds do not clash.
    """
    p = settings.plus
    folder = settings.cache_dir / f"{RANKER_SPLIT_DIR}{p.tag}"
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
    sizes = ValidationSettings(n_val=p.ranker_playlists, seed=p.ranker_seed)
    split = build_split(dataset.train, sizes, exclude)
    split_id = hashlib.md5("\n".join(split.queries.ids).encode("utf-8")).hexdigest()[:10]
    cache.save_split(folder, split, {**expected, "split_id": split_id})
    log.info("ranker split %s: %s playlists", split_id, f"{len(split):,}")
    return split


def artifacts_fingerprint(settings: Settings, frozen: FrozenSplit, ranker_split: ValidationSplit) -> dict:
    """What the saved feature frames depend on (ranker settings other than ``max_neg`` are excluded)."""
    s = settings.to_dict()
    plus = {
        k: v
        for k, v in s["plus"].items()
        if k not in ("use_catboost", "tag", "sasrec_features", "late_features")
        and not (k == "hard_neg" and v == 0)
    }
    return {
        "format": ARTIFACTS_FORMAT,
        "split_id": frozen.split_id,
        "ranker_ids": hashlib.md5("\n".join(ranker_split.queries.ids).encode("utf-8")).hexdigest()[:10],
        "candidates": {
            k: v
            for k, v in s["candidates"].items()
            if not (k.startswith("svd_") and "svd" not in settings.plus.generators)
            and not (k.startswith("artist_cooc_") and "artist_cooc" not in settings.plus.generators)
        },
        "plus": plus,
        "start_weights": s["level2"]["weights"],
        "tuning": {k: s["tuning"][k] for k in ("grid", "rounds", "max_playlists")},
        "max_neg": settings.ranking.max_neg,
        "seed": settings.seed,
    }


def load_artifacts(
    settings: Settings, frozen: FrozenSplit, ranker_split: ValidationSplit, strict: bool = True
) -> Artifacts | None:
    """Saved feature frames if their fingerprint matches the current settings, else ``None``.

    ``strict=False`` (ensemble) only requires the same validation and ranker splits: the frames may have been
    built with other candidate settings (e.g. a ``plus.tag`` variant run with ``--set`` overrides).
    """
    folder = level5_dir(settings)
    path = folder / "artifacts.json"
    if not path.exists():
        return None
    meta = cache.load_json(path)
    wanted = json.loads(json.dumps(artifacts_fingerprint(settings, frozen, ranker_split)))
    saved = meta.get("fingerprint", {})
    keys = wanted if strict else ("format", "split_id", "ranker_ids")
    if any(saved.get(k) != wanted[k] for k in keys):
        log.info("level 5: saved feature frames in %s do not match the current settings", folder)
        return None
    pops = cache.load_arrays(folder / "pop.npz")
    return Artifacts(
        cache.load_frame(folder / "val_frame.parquet"),
        cache.load_frame(folder / "train_rows.parquet"),
        pops["val"],
        pops["full"],
        meta,
    )


def build_artifacts(
    settings: Settings, dataset: Dataset, frozen: FrozenSplit, ranker_split: ValidationSplit
) -> None:
    """Build and save the validation frame, the sampled ranker rows and the test frame."""
    folder = level5_dir(settings)
    (folder / "artifacts.json").unlink(missing_ok=True)
    with timed(log, "fit generators (training minus validation and ranker split)"):
        ctx = Context(
            _fit_playlists(settings, dataset, [frozen.split, ranker_split]), dataset.catalog.n_items
        )
        resources = generator_resources(settings, dataset, frozen, ranker_split)
        gens = make_generators(list(settings.plus.generators), ctx, settings.candidates, resources)
        names = [g.name for g in gens]
    with timed(log, "validation pool + blend + features"):
        val_frame, weights, recall = _validation_frame(settings, dataset, frozen.split, ctx, gens, names)
        features = feature_columns(val_frame)
        cache.save_frame(val_frame, folder / "val_frame.parquet")
        del val_frame
    with timed(log, f"ranker split: {len(ranker_split):,} playlists in chunks"):
        cache.save_frame(
            _ranker_rows(settings, dataset, ranker_split, ctx, gens, names, weights),
            folder / "train_rows.parquet",
        )
    pop_val = ctx.pop.copy()
    del ctx, gens
    gc.collect()
    with timed(log, "test: refit + pool + features"):
        ctx_full, test_frame = _test_frame(settings, dataset, names, weights, resources)
        cache.save_frame(test_frame, folder / "test_frame.parquet")
        cache.save_arrays({"val": pop_val, "full": ctx_full.pop}, folder / "pop.npz")
        del test_frame, ctx_full
    gc.collect()
    cache.save_json(
        {
            "fingerprint": artifacts_fingerprint(settings, frozen, ranker_split),
            "weights": weights,
            "generators": names,
            "features": features,
            "recall": recall.to_dict(),
        },
        folder / "artifacts.json",
    )


class _SeedLists:
    """Duck-typed :class:`Playlists` over generator queries (``tracks(i)`` = seeds) for the sequence model."""

    def __init__(self, queries: list) -> None:
        self.queries = queries

    def __len__(self) -> int:
        return len(self.queries)

    def tracks(self, i: int) -> np.ndarray:
        return self.queries[i].seeds


def generator_resources(
    settings: Settings, dataset: Dataset, frozen: FrozenSplit, ranker_split: ValidationSplit
):
    """Generator resources; with ``seq`` in ``plus.generators`` also the SASRec top-k function.

    The SASRec model is the one of the SASRec features (trained without validation and ranker-split
    playlists, saved in the level-5 folder): trained once, reused for the features and the test pool.
    """
    resources = resources_of(dataset)
    if "seq" not in settings.plus.generators:
        return resources
    model = SASRecPlus(settings, dataset, frozen, ranker_split).model
    batch = settings.sequence.infer_batch

    def topk(queries: list, k: int) -> np.ndarray:
        seeds = _SeedLists(queries)
        vectors, ok = model.playlist_vectors(seeds, batch)
        return model.top_tracks(vectors, ok, seeds, k, batch)

    return replace(resources, sequence=topk)


def _fit_playlists(settings: Settings, dataset: Dataset, held_out: list[ValidationSplit]) -> Playlists:
    """Training playlists minus the held-out splits, plus (transductive) their seeds."""
    ids = np.concatenate([s.queries.ids for s in held_out])
    rest = dataset.train.select(~pd.Index(dataset.train.ids).isin(ids))
    if not settings.plus.transductive:
        return rest
    seeds = [s.queries.select(s.queries.lengths >= settings.data.min_playlist_tracks) for s in held_out]
    return concat_playlists([rest, *seeds])


def _validation_frame(settings, dataset, split: ValidationSplit, ctx, gens, names):
    hidden = (split.hidden_offsets, split.hidden_items)
    pool = build_candidates(gens, split.queries, settings.candidates, hidden)
    recall = candidate_recall(pool, split.queries, split.n_hidden)
    frame = add_zscores(pool.frame, names)
    with timed(log, "tune blend weights on Val-A"):
        tune_ids = val_a_halves(split, settings.seed)[0]
        weights = tune_weights(
            frame,
            split.select(pd.Index(split.queries.ids).isin(tune_ids)),
            names,
            settings.level2.weights,
            settings.tuning,
            settings.seed,
        )
    apply_blend(frame, weights)
    _features(settings, dataset, frame, split.queries, ctx, names, gens)
    frame[PART] = frame[PLAYLIST_ID].map(dict(zip(split.queries.ids, split.parts, strict=True)))
    return frame, weights, recall


def _features(settings, dataset, frame, queries, ctx, names, gens=()) -> None:
    add_features(frame, queries, names, ctx.pop, dataset.catalog, dataset.collab, dataset.audio)
    affinity = next((g.affinity for g in gens if g.name == "artist_cooc"), None)
    if affinity is not None:  # with the artist_cooc generator: art_aff + artist_pop_rank
        add_artist_features(frame, queries, affinity, dataset.catalog.artist, ctx.pop)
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
        _features(settings, dataset, frame, part.queries, ctx, names, gens)
        parts.append(
            sample_training_rows(
                frame, settings.ranking.max_neg, settings.seed + start, settings.plus.hard_neg
            )
        )
        log.info(
            "  ranker split: %s/%s playlists, %s sampled rows so far",
            f"{start + len(part):,}",
            f"{len(split):,}",
            f"{sum(len(p) for p in parts):,}",
        )
    return pd.concat(parts, ignore_index=True)


def _test_fit_playlists(settings: Settings, dataset: Dataset) -> Playlists:
    """Playlists the test-time models are fitted on: all training playlists (+ test seeds if transductive)."""
    if not settings.plus.transductive:
        return dataset.train
    seeds = dataset.test.select(dataset.test.lengths >= settings.data.min_playlist_tracks)
    return concat_playlists([dataset.train, seeds])


def late_features(settings: Settings, dataset: Dataset, fit: Playlists) -> LateFeatures:
    """:class:`LateFeatures` fitted on ``fit`` (same weighting as the co-occurrence generator)."""
    c = settings.candidates
    return LateFeatures(
        fit,
        dataset.catalog.n_items,
        dataset.catalog.artist,
        dataset.catalog.album,
        (c.cooc_a, c.cooc_b, c.cooc_c, c.knn_max_rows),
    )


def _test_frame(settings, dataset, names, weights, resources) -> tuple[Context, pd.DataFrame]:
    ctx = Context(_test_fit_playlists(settings, dataset), dataset.catalog.n_items)
    gens = make_generators(names, ctx, settings.candidates, resources)
    pool = build_candidates(gens, dataset.test, settings.candidates)
    frame = apply_blend(add_zscores(pool.frame, names), weights)
    _features(settings, dataset, frame, dataset.test, ctx, names, gens)
    return ctx, frame
