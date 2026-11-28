"""Group helpers on integer arrays (rows grouped by playlist). NumPy only, no I/O."""

from __future__ import annotations

import numpy as np


def as_index(mask_or_index: np.ndarray) -> np.ndarray:
    """Positions selected by a boolean mask, or the index array itself."""
    mask_or_index = np.asarray(mask_or_index)
    return np.flatnonzero(mask_or_index) if mask_or_index.dtype == bool else mask_or_index


def positions_in_runs(sorted_codes: np.ndarray) -> np.ndarray:
    """0-based position of every element inside its run of equal consecutive codes.

    Example: ``[4, 4, 7, 7, 7, 9] -> [0, 1, 0, 1, 2, 0]``. Sort by group first (e.g. ``np.lexsort``).
    """
    n = len(sorted_codes)
    if n == 0:
        return np.zeros(0, np.int64)
    starts = np.r_[0, np.flatnonzero(np.diff(sorted_codes)) + 1]
    return np.arange(n) - np.repeat(starts, np.diff(np.r_[starts, n]))


def within_group_rank(codes: np.ndarray, values: np.ndarray) -> np.ndarray:
    """(n,) float32 0-based descending rank of ``values`` inside each group of ``codes`` (ties: stable)."""
    order = np.lexsort((-np.asarray(values), codes))
    rank = np.empty(len(order), np.float32)
    rank[order] = positions_in_runs(codes[order])
    return rank
