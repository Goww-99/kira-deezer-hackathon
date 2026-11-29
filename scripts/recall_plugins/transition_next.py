"""transition_next: tracks that FOLLOW the last seeds in fit playlists are likely hidden continuations.

For ordered scenarios only: for each of the last ``L`` seeds, take up to ``CAP_ROWS`` fit playlists containing
it, and collect the tracks within ``W`` positions after it (weight ``1/distance`` and ``0.5**k`` for the k-th
seed from the end). Then (a) inject the top-``N`` counted tracks absent from the frame at position ``P``
and/or (b) boost frame rows by ``w * count / max_count``.
The raw (item, distance, seed rank) windows are cached per (ctx, playlist) so GRID calls are cheap.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from recall_plugins import Ctx

NAME = "transition_next"
CAP_ROWS = 1500  # fit playlists sampled per seed
MAX_W = 10  # widest window cached
MAX_L = 3  # most last seeds cached

GRID: list[dict] = [
    {"W": 3, "N": 3, "P": 30, "L": 1, "w": 0.0},  # conservative
    {"W": 3, "N": 3, "P": 10, "L": 1, "w": 0.0},
    {"W": 10, "N": 3, "P": 10, "L": 1, "w": 0.0},
    {"W": 3, "N": 8, "P": 30, "L": 1, "w": 0.0},
    {"W": 10, "N": 8, "P": 30, "L": 1, "w": 0.0},
    {"W": 10, "N": 8, "P": 10, "L": 1, "w": 0.0},
    {"W": 10, "N": 8, "P": 30, "L": 3, "w": 0.0},
    {"W": 10, "N": 0, "P": 30, "L": 1, "w": 3.0},  # boost only
    {"W": 3, "N": 0, "P": 30, "L": 3, "w": 10.0},  # boost only, strong
    {"W": 3, "N": 3, "P": 10, "L": 1, "w": 3.0},
]

_CACHE: dict[tuple[int, str], tuple[np.ndarray, np.ndarray, np.ndarray]] = {}


def _windows(ctx: Ctx, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """(items, distance) of tracks within MAX_W positions after ``seed`` in up to CAP_ROWS fit playlists."""
    rows = ctx.Xc[:, int(seed)].indices
    empty = np.zeros(0, np.int64)
    if len(rows) == 0:
        return empty, empty
    if len(rows) > CAP_ROWS:
        rows = rows[np.linspace(0, len(rows) - 1, CAP_ROWS).astype(np.int64)]
    off = np.asarray(ctx.fit.offsets, np.int64)
    all_items = np.asarray(ctx.fit.items)
    start, end = off[rows], off[rows + 1]
    lens = end - start
    if lens.sum() == 0:
        return empty, empty
    idx = np.repeat(start - np.cumsum(np.r_[0, lens[:-1]]), lens) + np.arange(lens.sum())
    hit = np.flatnonzero(all_items[idx] == seed)
    if len(hit) == 0:
        return empty, empty
    row_of = np.repeat(np.arange(len(rows)), lens)[hit]
    first = np.r_[True, row_of[1:] != row_of[:-1]]  # first occurrence per row
    pos = idx[hit[first]]  # absolute position of the seed in fit.items
    row_end = end[row_of[first]]
    d = np.arange(1, MAX_W + 1)
    cand = pos[:, None] + d[None, :]
    ok = cand < row_end[:, None]
    return all_items[cand[ok]].astype(np.int64), np.broadcast_to(d, cand.shape)[ok].astype(np.int64)


def _raw(ctx: Ctx, pid: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Cached (item, distance, seed rank from the end) for a playlist (empty when not ordered / no seeds)."""
    key = (id(ctx), pid)
    if key not in _CACHE:
        seeds = ctx.seeds(pid)
        its, ds, ks = [], [], []
        if ctx.ordered(pid) and len(seeds):
            for k, seed in enumerate(seeds[::-1][:MAX_L]):
                i, d = _windows(ctx, int(seed))
                its.append(i)
                ds.append(d)
                ks.append(np.full(len(i), k, np.int64))
        z = np.zeros(0, np.int64)
        _CACHE[key] = (
            np.concatenate(its) if its else z,
            np.concatenate(ds) if ds else z,
            np.concatenate(ks) if ks else z,
        )
    return _CACHE[key]


def _counts(ctx: Ctx, pid: str, W: int, L: int) -> tuple[np.ndarray, np.ndarray]:
    """(items, score) sorted by score desc, seeds removed; score = sum of 1/distance * 0.5**seed_rank."""
    it, d, k = _raw(ctx, pid)
    m = (d <= W) & (k < L)
    if not m.any():
        return np.zeros(0, np.int64), np.zeros(0)
    uniq, inv = np.unique(it[m], return_inverse=True)
    sc = np.bincount(inv.ravel(), weights=(1.0 / d[m]) * 0.5 ** k[m])
    keep = ~np.isin(uniq, ctx.seeds(pid))
    uniq, sc = uniq[keep], sc[keep]
    order = np.argsort(-sc, kind="stable")
    return uniq[order], sc[order]


def apply(frame: pd.DataFrame, ctx: Ctx, params: dict) -> pd.DataFrame:
    """Inject top-N next-track candidates at position P and/or boost frame rows by w * normalised count."""
    W, N, P = int(params.get("W", 3)), int(params.get("N", 3)), float(params.get("P", 30))
    L, w = int(params.get("L", 1)), float(params.get("w", 0.0))
    min_score = float(params.get("min_score", 1.0))  # at least one adjacent transition (or equivalent)
    out = frame.copy()
    out["s"] = out["s"].astype(np.float64)
    s_col = out["s"].to_numpy().copy()
    item_col = out["item"].to_numpy()
    adds = []
    for pid, idx in out.groupby("playlist_id", sort=False).indices.items():
        if not ctx.ordered(pid):
            continue
        items, sc = _counts(ctx, str(pid), W, L)
        if len(items) == 0:
            continue
        fr = item_col[idx]
        if w > 0:
            norm = dict(zip(items.tolist(), (sc / sc[0]).tolist(), strict=True))
            s_col[idx] += w * np.array([norm.get(int(x), 0.0) for x in fr])
        if N > 0:
            fresh = ~np.isin(items, fr) & (sc >= min_score)
            top = items[fresh][:N]
            if len(top):
                s = -(P - 0.5) - np.arange(len(top)) * 1e-3
                adds.append(pd.DataFrame({"playlist_id": pid, "item": top, "s": s}))
    out["s"] = s_col
    if adds:
        out = pd.concat([out, *adds], ignore_index=True)
    out["item"] = out["item"].astype(np.int64)
    return out[["playlist_id", "item", "s"]]
