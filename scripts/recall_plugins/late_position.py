"""late_position: in ordered scenarios favour tracks that usually appear AFTER position k in fit playlists.

Seeds of ordered scenarios (first5/first10/title_10/title_1) are the first k tracks; the hidden ones sit at
positions >= k. For each track, p_late(T) = smoothed share of its fit occurrences at position >= T
(T in THRESHOLDS). Ordered-scenario rows get ``s += w * z(logit p_late)`` (z within playlist), optionally only
for rows ranked >= K0 (the confident top stays put). Unordered scenarios are returned unchanged.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

NAME = "late_position"
GRID: list[dict] = [
    {"w": 0.5, "k0": 20, "a": 20.0},  # conservative
    {"w": 1.0, "k0": 0, "a": 20.0},
    {"w": 1.0, "k0": 20, "a": 20.0},
    {"w": 3.0, "k0": 0, "a": 20.0},
    {"w": 3.0, "k0": 20, "a": 20.0},
    {"w": 8.0, "k0": 0, "a": 20.0},
    {"w": 8.0, "k0": 20, "a": 20.0},
    {"w": 3.0, "k0": 10, "a": 5.0},
    {"w": 3.0, "k0": 10, "a": 100.0},
]
THRESHOLDS = np.array([1, 5, 10, 25], np.int64)
_CACHE: dict[int, np.ndarray] = {}


def _late_counts(ctx) -> np.ndarray:
    """Cached (n_items, 1 + len(THRESHOLDS)) table: [fit count, count at position >= T for each T]."""
    key = id(ctx)
    if key not in _CACHE:
        off = np.asarray(ctx.fit.offsets, np.int64)
        items = np.asarray(ctx.fit.items, np.int64)
        n = int(ctx.catalog.n_items)
        lengths = np.diff(off)
        pos = np.arange(len(items), dtype=np.int64) - np.repeat(off[:-1], lengths)
        tab = np.empty((n, 1 + len(THRESHOLDS)), np.float64)
        tab[:, 0] = np.bincount(items, minlength=n)[:n]
        for j, t in enumerate(THRESHOLDS):
            tab[:, 1 + j] = np.bincount(items[pos >= t], minlength=n)[:n]
        _CACHE.clear()
        _CACHE[key] = tab
    return _CACHE[key]


def apply(frame: pd.DataFrame, ctx, params: dict) -> pd.DataFrame:
    """Re-score ordered-scenario rows by the smoothed log-odds that the track appears at position >= k."""
    w = float(params.get("w", 3.0))
    k0 = int(params.get("k0", 0))
    a = float(params.get("a", 20.0))
    out = frame[["playlist_id", "item", "s"]].copy()
    if out.empty or w == 0.0:
        return out
    tab = _late_counts(ctx)
    pids = out["playlist_id"].astype(str)
    upid = pids.unique()
    nseed = np.array([len(ctx.seeds(p)) if ctx.ordered(p) else 0 for p in upid], np.int64)
    # threshold column: nearest threshold <= k (k = seed count); 0 -> no signal
    col = np.searchsorted(THRESHOLDS, nseed, side="right")  # 0 when k < 1, else index+1 into tab
    pid_col = pd.Series(col, index=upid)
    rc = pid_col.reindex(pids.to_numpy()).to_numpy()
    active = rc > 0
    if not active.any():
        return out
    s = out["s"].to_numpy(np.float64)
    items = out["item"].to_numpy(np.int64)
    rank = -s  # ~ rank-1
    active &= rank >= k0 - 0.5
    if not active.any():
        return out
    it = items[active]
    c = rc[active]
    cnt = tab[it, 0]
    late = tab[it, c]
    glob = (tab.sum(axis=0) / max(tab[:, 0].sum(), 1.0))[c]  # global late share at the row's threshold
    p = (late + a * glob) / (cnt + a)
    p = np.clip(p, 1e-4, 1 - 1e-4)
    lo = np.log(p / (1 - p))
    g = pd.Series(lo).groupby(pids.to_numpy()[active])
    mu = g.transform("mean").to_numpy()
    sd = g.transform("std", ddof=0).to_numpy()
    z = np.where(sd > 1e-9, (lo - mu) / np.where(sd > 1e-9, sd, 1.0), 0.0)
    s = s.copy()
    s[active] += w * z
    out["s"] = s
    return out
