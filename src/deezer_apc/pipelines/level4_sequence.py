"""Level 4: SASRec sequence model as extra ranker features on the level-2 pools -> ``submission_4``.

Steps:
1. SASRec is trained on the training playlists *without* the validation playlists (or loaded from
   ``<cache_dir>/<profile>/level4/sasrec_<settings hash>.pt`` when settings and split match, e.g. after
   a previous run or ``tune --level 4``).
2. Sanity check on Val-B: SASRec alone (its own top 50 over the vocabulary) against popularity; on seeded
   scenarios it should clearly beat popularity, otherwise train longer before trusting it.
3. Every candidate of the level-2 pools gets ``s_sasrec`` (dot product of the playlist state and the track
   embedding; NaN when out of vocabulary / no seeds) and ``r_sasrec`` (within-playlist rank), then the level-3
   rankers are retrained and compared on Val-B. With ``sequence.refit_full`` the model is retrained on all
   training playlists for the test features (``sasrec_full.pt``); otherwise the validation model is reused.

Keep ``submission_4`` only if its Val-B beats level 3 (see ``outputs/experiments.csv``).
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from deezer_apc.config import Settings
from deezer_apc.domain.grouping import within_group_rank
from deezer_apc.domain.types import ITEM, N_RECOMMENDATIONS, PLAYLIST_ID, Playlists, ValidationSplit
from deezer_apc.evaluation.metrics import ScoreReport, evaluate_predictions
from deezer_apc.evaluation.reports import compare_reports
from deezer_apc.logging_utils import get_logger, timed
from deezer_apc.pipelines.common import fill_order, get_split, training_without
from deezer_apc.pipelines.level3_ranker import Level3Result, run_ranker
from deezer_apc.sequence.sasrec import SASRecModel, build_vocabulary, model_identity
from deezer_apc.submission.writer import fill_predictions

log = get_logger(__name__)
LEVEL, EXPERIMENT = 4, "4_sequence"
SCORE, RANK = "s_sasrec", "r_sasrec"


class SASRecFeatures:
    """Trains / loads SASRec and adds ``s_sasrec`` / ``r_sasrec`` to candidate frames."""

    def __init__(self) -> None:
        self.models: dict[str, SASRecModel] = {}
        self.settings: Settings | None = None
        self.sanity: ScoreReport | None = None

    def prepare(self, settings: Settings, dataset, split: ValidationSplit) -> list[str]:
        """Train or load the model(s) and run the Val-B sanity check; returns report lines."""
        self.settings = settings
        frozen = get_split(settings, dataset)
        folder = settings.cache_dir / f"level{LEVEL}"
        train_val = training_without(dataset, split)
        self.models["val"] = _fit_or_load(
            settings, dataset, train_val, folder, "sasrec", {"split_id": frozen.split_id, "train": "val"}
        )
        if settings.sequence.refit_full:
            self.models["test"] = _fit_or_load(
                settings,
                dataset,
                dataset.train,
                folder,
                "sasrec_full",
                {"split_id": frozen.split_id, "train": "all"},
            )
        else:
            self.models["test"] = self.models["val"]
        with timed(log, "SASRec sanity check on Val-B"):
            text, self.sanity = _sanity(self.models["val"], settings, dataset, split, train_val)
        return [text]

    def add(self, frame: pd.DataFrame, queries: Playlists, split_kind: str) -> None:
        """Add the SASRec score and within-playlist rank to every candidate row."""
        s = self.settings.sequence
        model = self.models[split_kind]
        vectors, ok = model.playlist_vectors(queries, s.infer_batch)
        rows = pd.Index(queries.ids).get_indexer(frame[PLAYLIST_ID].to_numpy())
        scores = model.score_pairs(vectors, ok, rows, frame[ITEM].to_numpy(), s.score_chunk_rows)
        frame[SCORE] = scores
        codes = pd.factorize(frame[PLAYLIST_ID].to_numpy())[0]
        frame[RANK] = within_group_rank(codes, np.nan_to_num(scores, nan=-np.inf))
        coverage = float(np.isfinite(scores).mean()) if len(scores) else 0.0
        log.info("SASRec features (%s): %.1f%% of candidate rows scored", split_kind, 100 * coverage)


def model_path(folder: Path, stem: str, settings: Settings) -> Path:
    """One file per SASRec configuration (``<stem>_<hash>.pt``), so tuned variants are kept side by side."""
    seq = model_identity(settings.sequence)  # runtime-only fields (batch sizes, device...) do not count
    digest = hashlib.md5(json.dumps(seq, sort_keys=True).encode("utf-8")).hexdigest()[:8]
    return folder / f"{stem}_{digest}.pt"


def _fit_or_load(settings, dataset, train: Playlists, folder: Path, stem: str, meta: dict) -> SASRecModel:
    """Load a matching saved model (per-configuration or legacy ``<stem>.pt`` file), else train + save."""
    n_items = dataset.catalog.n_items
    path = model_path(folder, stem, settings)
    for candidate in (path, folder / f"{stem}.pt"):
        model = SASRecModel.load(candidate, settings.sequence, n_items, meta)
        if model is not None:
            return model
    vocab = build_vocabulary(train, n_items, settings.sequence)
    with timed(log, f"train SASRec ({meta['train']} training playlists)"):
        model = SASRecModel(vocab, n_items, settings.sequence, settings.seed).fit(train)
    model.save(path, meta)
    return model


def _sanity(
    model: SASRecModel, settings: Settings, dataset, split: ValidationSplit, train: Playlists
) -> tuple[str, ScoreReport]:
    """Val-B score of SASRec alone vs popularity (both filled to 50 with popular tracks)."""
    measure = split.parts == "B"
    val_b = split.select(measure)
    pop = np.bincount(train.items, minlength=dataset.catalog.n_items)
    fallback = fill_order(pop, dataset.catalog)
    vectors, ok = model.playlist_vectors(val_b.queries, settings.sequence.infer_batch)
    top = model.top_tracks(vectors, ok, val_b.queries, N_RECOMMENDATIONS, settings.sequence.infer_batch)
    reports = {
        "popularity": evaluate_predictions(
            fill_predictions(np.full((len(val_b), N_RECOMMENDATIONS), -1), val_b.queries, fallback), val_b
        ),
        "SASRec alone": evaluate_predictions(fill_predictions(top, val_b.queries, fallback), val_b),
    }
    title = "SASRec sanity check on Val-B (should beat popularity on seeded scenarios):"
    return f"{title}\n{compare_reports(reports)}", reports["SASRec alone"]


def run_level4(settings: Settings) -> Level3Result:
    """Run level 4 end to end (needs ``run --level 2`` first, same profile and split)."""
    return run_ranker(settings, LEVEL, EXPERIMENT, SASRecFeatures())
