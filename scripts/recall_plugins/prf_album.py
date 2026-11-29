"""prf_album: pseudo-relevance feedback on albums.

Count albums among the playlist's current top-K predictions plus its seeds. Albums seen >= m times are
"confident": inject their most popular other tracks (not seeds, not already in the frame), up to N per
playlist, at position P. Unlike seed-based album completion, this also reaches title_only / title_1.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from . import Ctx

NAME = "prf_album"
GRID: list[dict] = [
    {"K": 10, "m": 3, "N": 3, "P": 40},  # conservative
    {"K": 10, "m": 2, "N": 5, "P": 20},
    {"K": 10, "m": 2, "N": 10, "P": 40},
    {"K": 10, "m": 3, "N": 5, "P": 20},
    {"K": 10, "m": 3, "N": 10, "P": 40},
    {"K": 20, "m": 2, "N": 5, "P": 20},
    {"K": 20, "m": 2, "N": 10, "P": 40},
    {"K": 20, "m": 3, "N": 5, "P": 20},
    {"K": 20, "m": 3, "N": 10, "P": 40},
    {"K": 20, "m": 4, "N": 10, "P": 30},
    {"K": 10, "m": 2, "N": 5, "P": 45},
]

_CACHE: dict[int, tuple[np.ndarray, np.ndarray]] = {}


def _index(ctx: Ctx) -> tuple[np.ndarray, np.ndarray]:
    """(keys, members): album codes and tracks sorted by album, then popularity descending. Cached per ctx."""
    hit = _CACHE.get(id(ctx))
    if hit is None:
        codes = np.asarray(ctx.catalog.album)
        valid = np.flatnonzero(codes >= 0)
        order = valid[np.lexsort((-ctx.pop[valid], codes[valid]))]
        hit = (codes[order], order.astype(np.int64))
        _CACHE.clear()
        _CACHE[id(ctx)] = hit
    return hit


def apply(frame: pd.DataFrame, ctx: Ctx, params: dict) -> pd.DataFrame:
    """Frame plus injected tracks of confident albums (see module docstring)."""
    k, m, n, p = int(params["K"]), int(params["m"]), int(params["N"]), float(params["P"])
    if frame.empty:
        return frame
    keys, members = _index(ctx)
    album = np.asarray(ctx.catalog.album)
    pids = frame["playlist_id"].astype(str).to_numpy()
    items = frame["item"].to_numpy(np.int64)
    s = frame["s"].to_numpy(np.float64)
    order = np.lexsort((-s, pids))
    pids, items = pids[order], items[order]
    starts = np.flatnonzero(np.r_[True, pids[1:] != pids[:-1]])
    ends = np.r_[starts[1:], len(pids)]
    base = -(p - 0.5)
    out_pid: list[np.ndarray] = []
    out_item: list[np.ndarray] = []
    for a, b in zip(starts, ends, strict=True):
        pid = pids[a]
        seeds = np.asarray(ctx.seeds(pid), np.int64)
        cand = np.concatenate([items[a : min(b, a + k)], seeds])
        al = album[cand]
        al = al[al >= 0]
        if len(al) == 0:
            continue
        codes, counts = np.unique(al, return_counts=True)
        keep = counts >= m
        if not keep.any():
            continue
        codes, counts = codes[keep], counts[keep]
        codes = codes[np.argsort(-counts, kind="stable")]
        exclude = np.concatenate([items[a:b], seeds])
        picked: list[np.ndarray] = []
        got = 0
        for c in codes:
            lo, hi = np.searchsorted(keys, [c, c + 1])
            mem = members[lo : min(hi, lo + n + len(exclude))]
            mem = mem[~np.isin(mem, exclude)][: n - got]
            if len(mem):
                picked.append(mem)
                got += len(mem)
            if got >= n:
                break
        if got:
            out_item.append(np.concatenate(picked))
            out_pid.append(np.full(got, pid, dtype=object))
    if not out_item:
        return frame
    new_items = np.concatenate(out_item)
    new_pids = np.concatenate(out_pid)
    starts_new = np.r_[0, np.cumsum([len(x) for x in out_item])[:-1]]
    j = np.arange(len(new_items)) - np.repeat(starts_new, [len(x) for x in out_item])
    add = pd.DataFrame({"playlist_id": new_pids, "item": new_items, "s": base - j * 1e-3})
    return pd.concat([frame[["playlist_id", "item", "s"]], add], ignore_index=True)
