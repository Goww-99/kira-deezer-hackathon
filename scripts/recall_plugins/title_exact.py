"""title_exact: tracks popular among fit playlists with EXACTLY the same normalised title.

For a titled query playlist, gather the fit playlists sharing its normalised title, count each track among
them and score ``share = count / (n_rows + smooth)``. Then (a) inject the top-N tracks not already in the
frame at position P and/or (b) boost frame rows by ``w * share`` positions.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from deezer_apc.domain.types import ITEM, PLAYLIST_ID

from . import Ctx

NAME = "title_exact"

TITLE_ONLY = ("title_only",)
TITLE_LOW = ("title_only", "title_1")
ALL_TITLED = ("title_only", "title_1", "title_10", "title_25rand")

GRID: list[dict] = [
    {"scen": TITLE_ONLY, "n": 5, "p": 30, "w": 0.0},  # conservative
    {"scen": TITLE_ONLY, "n": 5, "p": 10, "w": 0.0},
    {"scen": TITLE_ONLY, "n": 15, "p": 10, "w": 0.0},
    {"scen": TITLE_ONLY, "n": 15, "p": 30, "w": 0.0},
    {"scen": TITLE_LOW, "n": 15, "p": 30, "w": 0.0},
    {"scen": ALL_TITLED, "n": 5, "p": 10, "w": 0.0},
    {"scen": ALL_TITLED, "n": 5, "p": 30, "w": 0.0},
    {"scen": ALL_TITLED, "n": 15, "p": 10, "w": 0.0},
    {"scen": ALL_TITLED, "n": 15, "p": 30, "w": 0.0},
    {"scen": ALL_TITLED, "n": 0, "p": 30, "w": 5.0},
    {"scen": ALL_TITLED, "n": 0, "p": 30, "w": 20.0},
    {"scen": TITLE_LOW, "n": 10, "p": 20, "w": 10.0},
]

TOP_K = 200  # tracks kept per title
MAX_ROWS = 20_000  # fit playlists sampled per title (very common titles)
_CACHE: dict = {}


def _title_index(ctx: Ctx) -> dict:
    """Per-ctx cache: title -> (sorted fit rows, offsets) via factorize, plus per-title top-track lists."""
    key = id(ctx)
    c = _CACHE.get(key)
    if c is None:
        _CACHE.clear()
        codes, uniques = pd.factorize(pd.Series(ctx.fit.titles, dtype=object).fillna(""), sort=False)
        order = np.argsort(codes, kind="stable")
        starts = np.searchsorted(codes[order], np.arange(len(uniques) + 1))
        c = {"index": pd.Index(uniques), "order": order, "starts": starts, "top": {}}
        _CACHE[key] = c
    return c


def _top_for_title(ctx: Ctx, c: dict, title: str, smooth: float) -> tuple[np.ndarray, np.ndarray, int]:
    """(items, share, n_rows) of the TOP_K most frequent tracks among fit playlists titled ``title``."""
    hit = c["top"].get((title, smooth))
    if hit is not None:
        return hit
    code = c["index"].get_indexer([title])[0]
    empty = (np.zeros(0, np.int64), np.zeros(0, np.float64), 0)
    if code < 0:
        c["top"][(title, smooth)] = empty
        return empty
    rows = c["order"][c["starts"][code] : c["starts"][code + 1]][:MAX_ROWS]
    items = ctx.X[rows].indices
    if len(items) == 0:
        c["top"][(title, smooth)] = empty
        return empty
    uniq, cnt = np.unique(items, return_counts=True)
    k = min(TOP_K, len(uniq))
    sel = np.argpartition(-cnt, k - 1)[:k]
    sel = sel[np.lexsort((uniq[sel], -cnt[sel]))]
    out = (uniq[sel].astype(np.int64), cnt[sel] / (len(rows) + smooth), len(rows))
    c["top"][(title, smooth)] = out
    return out


def apply(frame: pd.DataFrame, ctx: Ctx, params: dict) -> pd.DataFrame:
    """Inject top-``n`` exact-title tracks at position ``p`` and/or boost frame rows by ``w * share``."""
    scen = set(params.get("scen", ALL_TITLED))
    n = int(params.get("n", 5))
    p = float(params.get("p", 30))
    w = float(params.get("w", 0.0))
    smooth = float(params.get("smooth", 5.0))
    min_rows = int(params.get("min_rows", 3))
    min_count = float(params.get("min_count", 2))
    frame = frame[[PLAYLIST_ID, ITEM, "s"]].copy()
    if n <= 0 and w == 0:
        return frame
    c = _title_index(ctx)
    add_p, add_i, add_s, b_p, b_i, b_v = [], [], [], [], [], []
    for pid, items_in in frame.groupby(PLAYLIST_ID, sort=False)[ITEM]:
        pid = str(pid)
        if ctx.scen.get(pid) not in scen:
            continue
        title = ctx.title(pid)
        if not title:
            continue
        items, share, n_rows = _top_for_title(ctx, c, title, smooth)
        if n_rows < min_rows or len(items) == 0:
            continue
        keep = share * (n_rows + smooth) >= min_count
        keep &= ~np.isin(items, ctx.seeds(pid))
        items, share = items[keep], share[keep]
        if w != 0 and len(items):
            b_p.append(np.full(len(items), pid, object))
            b_i.append(items)
            b_v.append(w * share)
        if n > 0 and len(items):
            new = items[~np.isin(items, items_in.to_numpy())][:n]
            if len(new):
                add_p.append(np.full(len(new), pid, object))
                add_i.append(new)
                add_s.append(-(p - 0.5) - np.arange(len(new)) * 1e-3)
    out = frame
    if b_p:
        boost = pd.DataFrame(
            {PLAYLIST_ID: np.concatenate(b_p), ITEM: np.concatenate(b_i), "_b": np.concatenate(b_v)}
        )
        out = out.merge(boost, on=[PLAYLIST_ID, ITEM], how="left")
        out["s"] = out["s"] + out.pop("_b").fillna(0.0)
    if add_p:
        add = pd.DataFrame(
            {PLAYLIST_ID: np.concatenate(add_p), ITEM: np.concatenate(add_i), "s": np.concatenate(add_s)}
        )
        out = pd.concat([out, add], ignore_index=True)
    out[ITEM] = out[ITEM].astype(np.int64)
    return out[[PLAYLIST_ID, ITEM, "s"]]
