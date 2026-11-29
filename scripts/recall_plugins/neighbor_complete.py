"""neighbor_complete: inject NEW candidates taken from near-duplicate fit playlists.

For a playlist with >= 2 seeds, the fit playlists sharing the largest share of its seeds
(share = shared / n_seeds >= T, and at least ``min_shared`` shared tracks) vote for their other tracks with
weight share**p. The top-N voted tracks that are neither seeds nor already in the frame are inserted at
position P (they extend the candidate pool rather than re-scoring it).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from deezer_apc.domain.types import ITEM, PLAYLIST_ID

NAME = "neighbor_complete"
GRID: list[dict] = [
    {"T": 0.7, "N": 3, "P": 40, "p": 4},  # conservative
    {"T": 0.7, "N": 3, "P": 20, "p": 4},
    {"T": 0.7, "N": 10, "P": 40, "p": 4},
    {"T": 0.7, "N": 10, "P": 20, "p": 4},
    {"T": 0.5, "N": 3, "P": 40, "p": 4},
    {"T": 0.5, "N": 3, "P": 20, "p": 4},
    {"T": 0.5, "N": 10, "P": 40, "p": 4},
    {"T": 0.5, "N": 10, "P": 20, "p": 4},
]

MAX_ROWS = 2000  # neighbour playlists kept per query (top by overlap)
KEEP = 200  # voted candidates cached per query (before removing frame items)
_CACHE: dict[tuple, tuple[np.ndarray, np.ndarray]] = {}


def _votes(ctx, pid: str, t: float, p: float, min_shared: int) -> tuple[np.ndarray, np.ndarray]:
    """(items, votes) sorted by decreasing vote, seeds excluded; empty when no qualifying neighbour."""
    key = (id(ctx), pid, t, p, min_shared)
    if key in _CACHE:
        return _CACHE[key]
    empty = (np.zeros(0, np.int64), np.zeros(0, np.float64))
    seeds = np.unique(ctx.seeds(pid).astype(np.int64))
    res = empty
    if len(seeds) >= 2:
        rows, cnt = np.unique(ctx.Xc[:, seeds].indices, return_counts=True)
        share = cnt / len(seeds)
        ok = (share >= t) & (cnt >= min_shared)
        rows, share = rows[ok], share[ok]
        if len(rows) > MAX_ROWS:
            top = np.argpartition(-share, MAX_ROWS - 1)[:MAX_ROWS]
            rows, share = rows[top], share[top]
        if len(rows):
            sub = ctx.X[rows]
            w = np.repeat(share**p, np.diff(sub.indptr))
            items, inv = np.unique(sub.indices.astype(np.int64), return_inverse=True)
            votes = np.bincount(inv, weights=w, minlength=len(items))
            keep = ~np.isin(items, seeds)
            items, votes = items[keep], votes[keep]
            order = np.lexsort((items, -votes))[:KEEP]
            res = (items[order], votes[order])
    _CACHE[key] = res
    return res


def apply(frame: pd.DataFrame, ctx, params: dict) -> pd.DataFrame:
    """Frame plus up to N new tracks per playlist inserted at position P (s = -(P - 0.5) - j*1e-3)."""
    t = float(params.get("T", 0.7))
    n = int(params.get("N", 3))
    pos = float(params.get("P", 40))
    p = float(params.get("p", 4))
    min_shared = int(params.get("min_shared", 2))
    base = frame[[PLAYLIST_ID, ITEM, "s"]]
    pids, items_new, s_new = [], [], []
    for pid, grp in base.groupby(PLAYLIST_ID, sort=False):
        cand, _ = _votes(ctx, str(pid), t, p, min_shared)
        if not len(cand):
            continue
        cand = cand[~np.isin(cand, grp[ITEM].to_numpy())][:n]
        if not len(cand):
            continue
        pids.extend([pid] * len(cand))
        items_new.append(cand)
        s_new.append(-(pos - 0.5) - np.arange(len(cand)) * 1e-3)
    if not pids:
        return base.copy()
    add = pd.DataFrame({PLAYLIST_ID: pids, ITEM: np.concatenate(items_new), "s": np.concatenate(s_new)})
    return pd.concat([base, add], ignore_index=True)
