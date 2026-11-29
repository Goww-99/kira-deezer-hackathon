"""cooc_expand: inject NEW candidates (outside the frame) from damped item co-occurrence with the seeds.

Per playlist: fit playlists sharing seeds (top ``MAX_ROWS`` by overlap, weight overlap / sqrt(len)) vote for
their tracks; votes are divided by pop**beta. The top-N tracks not in the seeds nor the frame are inserted at
rank P (tail positions replace the weakest picks). Candidate lists are cached per (ctx, playlist, beta).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from recall_plugins import Ctx

NAME = "cooc_expand"
GRID: list[dict] = [
    {"beta": 0.3, "n": 3, "pos": 45},  # conservative
    {"beta": 0.3, "n": 3, "pos": 30},
    {"beta": 0.3, "n": 8, "pos": 45},
    {"beta": 0.3, "n": 8, "pos": 30},
    {"beta": 0.6, "n": 3, "pos": 45},
    {"beta": 0.6, "n": 3, "pos": 30},
    {"beta": 0.6, "n": 8, "pos": 45},
    {"beta": 0.6, "n": 8, "pos": 30},
    {"beta": 0.45, "n": 5, "pos": 40},
    {"beta": 0.45, "n": 12, "pos": 38},
]
MAX_ROWS = 3000  # fit playlists kept per query (highest seed overlap)
KEEP = 400  # candidates cached per playlist (enough to skip the ~300 frame items)
_CACHE: dict[tuple, tuple[np.ndarray, np.ndarray]] = {}


def _gather(indptr: np.ndarray, indices: np.ndarray, ids: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Concatenated ``indices`` of the compressed rows/cols ``ids`` and the length of each one."""
    starts = indptr[ids].astype(np.int64)
    lens = indptr[ids + 1].astype(np.int64) - starts
    total = int(lens.sum())
    if total == 0:
        return np.zeros(0, indices.dtype), lens
    offs = np.repeat(starts - np.r_[0, np.cumsum(lens)[:-1]], lens)
    return indices[offs + np.arange(total)], lens


def _candidates(ctx: Ctx, pid: str, seeds: np.ndarray, beta: float) -> tuple[np.ndarray, np.ndarray]:
    """Top ``KEEP`` non-seed items by damped co-occurrence score (items, scores), best first; cached."""
    key = (id(ctx), pid, round(float(beta), 6))
    hit = _CACHE.get(key)
    if hit is not None:
        return hit
    empty = (np.zeros(0, np.int64), np.zeros(0, np.float64))
    seeds = np.unique(seeds.astype(np.int64))
    rows_all, _ = _gather(ctx.Xc.indptr, ctx.Xc.indices, seeds)
    if rows_all.size == 0:
        _CACHE[key] = empty
        return empty
    rows, overlap = np.unique(rows_all, return_counts=True)
    if rows.size > MAX_ROWS:
        top = np.argpartition(-overlap, MAX_ROWS - 1)[:MAX_ROWS]
        rows, overlap = rows[top], overlap[top]
    rows = rows.astype(np.int64)
    row_len = np.diff(ctx.X.indptr)[rows].astype(np.float64)
    w = overlap / np.sqrt(np.maximum(row_len, 1.0))
    cols, lens = _gather(ctx.X.indptr, ctx.X.indices, rows)
    items, inv = np.unique(cols, return_inverse=True)
    score = np.bincount(inv, weights=np.repeat(w, lens), minlength=items.size)
    score = score / np.power(np.maximum(ctx.pop[items].astype(np.float64), 1.0), beta)
    keep = ~np.isin(items, seeds)
    items, score = items[keep].astype(np.int64), score[keep]
    if items.size > KEEP:
        top = np.argpartition(-score, KEEP - 1)[:KEEP]
        items, score = items[top], score[top]
    order = np.lexsort((items, -score))
    _CACHE[key] = (items[order], score[order])
    return _CACHE[key]


def apply(frame: pd.DataFrame, ctx: Ctx, params: dict) -> pd.DataFrame:
    """Frame plus up to ``n`` new co-occurrence candidates per playlist inserted at rank ``pos``."""
    beta, n, pos = float(params.get("beta", 0.3)), int(params.get("n", 3)), float(params.get("pos", 45))
    if n <= 0 or frame.empty:
        return frame
    pids, add_items, add_s = [], [], []
    for pid, items in frame.groupby("playlist_id", sort=False)["item"]:
        seeds = ctx.seeds(str(pid))
        if seeds.size == 0:
            continue
        cand, _ = _candidates(ctx, str(pid), seeds, beta)
        new = cand[~np.isin(cand, items.to_numpy())][:n]
        if new.size == 0:
            continue
        pids += [pid] * new.size
        add_items.append(new)
        add_s.append(-(pos - 0.5) - np.arange(new.size) * 1e-3)
    if not add_items:
        return frame
    add = pd.DataFrame({"playlist_id": pids, "item": np.concatenate(add_items), "s": np.concatenate(add_s)})
    add["item"] = add["item"].astype(np.int64)
    return pd.concat([frame[["playlist_id", "item", "s"]], add], ignore_index=True)
