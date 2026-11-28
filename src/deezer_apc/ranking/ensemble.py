"""Rank averaging: combine several rankers' scores robustly to their different scales."""

from __future__ import annotations

import numpy as np
import pandas as pd

from deezer_apc.domain.grouping import within_group_rank
from deezer_apc.domain.types import PLAYLIST_ID


def rank_average(frame: pd.DataFrame, columns: list[str], weights: list[float] | None = None) -> np.ndarray:
    """Score = minus the weighted mean of each column's within-playlist rank (higher = better)."""
    weights = weights or [1.0] * len(columns)
    codes = pd.factorize(frame[PLAYLIST_ID].to_numpy())[0]
    total = np.zeros(len(frame), np.float64)
    for column, weight in zip(columns, weights, strict=True):
        total += weight * within_group_rank(codes, frame[column].to_numpy()).astype(np.float64)
    return (-total / sum(weights)).astype(np.float32)
