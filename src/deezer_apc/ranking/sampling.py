"""Training rows for the rankers: every positive plus up to ``max_neg`` random negatives per playlist.

Optionally ``hard_neg`` extra *hard* negatives per playlist: the highest-``blend`` negatives not yet drawn,
flagged ``_hard_neg = 1`` (random rows 0). They sit near the top-50 boundary the metric cares about, which
random negatives rarely reach; the flag lets a run train with or without them on the same saved rows.

Playlists without any positive candidate carry no ranking signal and are dropped. Rows come back grouped by
playlist (contiguous), as LightGBM / CatBoost groups require.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from deezer_apc.domain.grouping import positions_in_runs
from deezer_apc.domain.types import BLEND, LABEL, PLAYLIST_ID

HARD_NEG = "_hard_neg"
"""Flag column of the extra hard negatives (leading underscore: never a model feature)."""


def sample_training_rows(frame: pd.DataFrame, max_neg: int, seed: int, hard_neg: int = 0) -> pd.DataFrame:
    """All positives + at most ``max_neg`` random negatives per playlist (seeded), grouped by playlist.

    With ``hard_neg > 0`` also up to ``hard_neg`` of the remaining negatives with the highest ``blend`` score,
    flagged in :data:`HARD_NEG` (the column is only added in that case).
    """
    codes = pd.factorize(frame[PLAYLIST_ID].to_numpy())[0]
    labels = frame[LABEL].to_numpy()
    has_pos = np.bincount(codes, weights=labels, minlength=codes.max(initial=-1) + 1)[codes] > 0
    rng = np.random.default_rng(seed)
    noise = rng.random(len(frame))
    negatives = np.flatnonzero(has_pos & (labels == 0))
    order = negatives[np.lexsort((noise[negatives], codes[negatives]))]  # random order inside each playlist
    rank = positions_in_runs(codes[order])
    keep = np.concatenate([np.flatnonzero(has_pos & (labels == 1)), order[rank < max_neg]])
    hard = np.zeros(0, np.int64)
    if hard_neg > 0:
        rest = order[rank >= max_neg]
        by_blend = rest[np.lexsort((-frame[BLEND].to_numpy()[rest], codes[rest]))]
        hard = by_blend[positions_in_runs(codes[by_blend]) < hard_neg]
    flag = np.r_[np.zeros(len(keep), np.int8), np.ones(len(hard), np.int8)]
    keep = np.concatenate([keep, hard])
    order_rows = np.argsort(codes[keep], kind="stable")
    out = frame.iloc[keep[order_rows]].reset_index(drop=True)
    if hard_neg > 0:
        out[HARD_NEG] = flag[order_rows]
    return out


def without_hard_negatives(rows: pd.DataFrame) -> pd.DataFrame:
    """``rows`` minus the flagged hard negatives (unchanged if there is no flag column)."""
    if HARD_NEG not in rows:
        return rows
    return rows[(rows[HARD_NEG] == 0).to_numpy()].reset_index(drop=True)


def group_sizes(frame: pd.DataFrame) -> np.ndarray:
    """Rows per playlist, in order of appearance (rows of a playlist must be contiguous)."""
    pid = frame[PLAYLIST_ID].to_numpy()
    if len(pid) == 0:
        return np.zeros(0, np.int64)
    starts = np.r_[0, np.flatnonzero(pid[1:] != pid[:-1]) + 1]
    return np.diff(np.r_[starts, len(pid)])
