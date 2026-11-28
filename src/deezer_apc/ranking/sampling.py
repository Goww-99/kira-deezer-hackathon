"""Training rows for the rankers: every positive plus up to ``max_neg`` random negatives per playlist.

Playlists without any positive candidate carry no ranking signal and are dropped. Rows come back grouped by
playlist (contiguous), as LightGBM / CatBoost groups require.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from deezer_apc.domain.types import LABEL, PLAYLIST_ID


def sample_training_rows(frame: pd.DataFrame, max_neg: int, seed: int) -> pd.DataFrame:
    """All positives + at most ``max_neg`` negatives per playlist (seeded), grouped by playlist."""
    codes = pd.factorize(frame[PLAYLIST_ID].to_numpy())[0]
    labels = frame[LABEL].to_numpy()
    has_pos = np.bincount(codes, weights=labels, minlength=codes.max(initial=-1) + 1)[codes] > 0
    rng = np.random.default_rng(seed)
    noise = rng.random(len(frame))
    negatives = np.flatnonzero(has_pos & (labels == 0))
    order = negatives[np.lexsort((noise[negatives], codes[negatives]))]  # random order inside each playlist
    c = codes[order]
    starts = np.r_[0, np.flatnonzero(np.diff(c)) + 1] if len(c) else np.zeros(0, int)
    rank = np.arange(len(c)) - np.repeat(starts, np.diff(np.r_[starts, len(c)]))
    keep = np.concatenate([np.flatnonzero(has_pos & (labels == 1)), order[rank < max_neg]])
    keep = keep[np.argsort(codes[keep], kind="stable")]
    return frame.iloc[keep].reset_index(drop=True)


def group_sizes(frame: pd.DataFrame) -> np.ndarray:
    """Rows per playlist, in order of appearance (rows of a playlist must be contiguous)."""
    pid = frame[PLAYLIST_ID].to_numpy()
    if len(pid) == 0:
        return np.zeros(0, np.int64)
    starts = np.r_[0, np.flatnonzero(pid[1:] != pid[:-1]) + 1]
    return np.diff(np.r_[starts, len(pid)])
