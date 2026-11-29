"""seed_artist_top: tracks of the dominant seed artist ranked by CO-OCCURRENCE with the seeds.

For each playlist, the target artists are those with >= ``a`` seeds (plus the artist of the LAST seed
when the scenario is ordered). Fit playlists containing >= 1 seed are gathered (capped at ``max_rows``);
every track of a target artist in them is counted (= number of fit playlists holding it and a seed).
- mode "inject": the top-``N`` of those tracks (count >= ``min_co``, not seeds, not already ranked
  above ``P``) are inserted at position ``P``.
- mode "boost": frame rows of a target artist get ``s += w * co / max(co)``.
"""

from __future__ import annotations

import zlib

import numpy as np
import pandas as pd

NAME = "seed_artist_top"
FEW = ("title_1", "first5")
ALL = ("title_1", "first5", "first10", "title_10", "title_25rand", "other")

GRID: list[dict] = [
    {"mode": "inject", "a": 2, "N": 3, "P": 35, "scen": FEW},  # conservative
    {"mode": "inject", "a": 2, "N": 3, "P": 15, "scen": FEW},
    {"mode": "inject", "a": 2, "N": 8, "P": 35, "scen": FEW},
    {"mode": "inject", "a": 1, "N": 3, "P": 35, "scen": FEW},
    {"mode": "inject", "a": 1, "N": 8, "P": 35, "scen": FEW},
    {"mode": "inject", "a": 1, "N": 3, "P": 15, "scen": FEW},
    {"mode": "inject", "a": 2, "N": 3, "P": 35, "scen": ALL},
    {"mode": "inject", "a": 2, "N": 8, "P": 35, "scen": ALL},
    {"mode": "inject", "a": 1, "N": 3, "P": 35, "scen": ALL},
    {"mode": "inject", "a": 1, "N": 8, "P": 15, "scen": ALL},
    {"mode": "boost", "a": 2, "w": 3.0, "scen": ALL},
    {"mode": "boost", "a": 1, "w": 6.0, "scen": FEW},
]

_CACHE: dict = {}
MAX_ROWS = 3000
MIN_CO = 2


def _targets(seeds: np.ndarray, artist: np.ndarray, a: int, ordered: bool) -> np.ndarray:
    """Artist codes with >= a seeds, plus the last seed's artist when the scenario is ordered."""
    arts = artist[seeds]
    arts = arts[arts >= 0]
    if len(arts) == 0:
        return np.zeros(0, np.int32)
    u, c = np.unique(arts, return_counts=True)
    out = set(u[c >= a].tolist())
    if ordered and artist[seeds[-1]] >= 0:
        out.add(int(artist[seeds[-1]]))
    return np.array(sorted(out), np.int32)


def _cooc(ctx, pid: str, a: int, max_rows: int) -> tuple[np.ndarray, np.ndarray]:
    """(items, counts) of target-artist tracks co-occurring with the seeds, sorted by count desc (cached)."""
    key = (id(ctx), pid, a, max_rows)
    if key in _CACHE:
        return _CACHE[key]
    empty = (np.zeros(0, np.int64), np.zeros(0, np.float64))
    seeds = ctx.seeds(pid)
    artist = ctx.catalog.artist
    res = empty
    if len(seeds):
        tg = _targets(seeds, artist, a, ctx.ordered(pid))
        if len(tg):
            Xc, X = ctx.Xc, ctx.X
            rows = np.unique(np.concatenate([Xc.indices[Xc.indptr[t] : Xc.indptr[t + 1]] for t in seeds]))
            if len(rows) > max_rows:  # deterministic subsample per playlist
                rng = np.random.default_rng(zlib.crc32(pid.encode()))
                rows = np.sort(rng.choice(rows, max_rows, replace=False))
            if len(rows):
                items = np.concatenate([X.indices[X.indptr[r] : X.indptr[r + 1]] for r in rows])
                items = items[np.isin(artist[items], tg)]
                items = items[~np.isin(items, seeds)]
                if len(items):
                    u, c = np.unique(items, return_counts=True)
                    order = np.lexsort((-ctx.pop[u], -c))
                    res = (u[order].astype(np.int64), c[order].astype(np.float64))
    _CACHE[key] = res
    return res


def apply(frame: pd.DataFrame, ctx, params: dict) -> pd.DataFrame:
    """Inject (or boost) co-occurrence-ranked tracks of the dominant seed artists."""
    mode = params.get("mode", "inject")
    a = int(params.get("a", 2))
    scen = set(params.get("scen", ALL))
    max_rows = int(params.get("max_rows", MAX_ROWS))
    min_co = float(params.get("min_co", MIN_CO))
    out = frame.copy()
    pids = out["playlist_id"].astype(str).to_numpy()
    if mode == "boost":
        w = float(params.get("w", 3.0))
        bonus = np.zeros(len(out))
        items = out["item"].to_numpy()
        for pid, idx in pd.Series(np.arange(len(out))).groupby(pids):
            if ctx.scen.get(pid) not in scen:
                continue
            u, c = _cooc(ctx, pid, a, max_rows)
            if len(u) == 0:
                continue
            ii = idx.to_numpy()
            o = np.argsort(u)
            su, sc = u[o], c[o]
            pos = np.minimum(np.searchsorted(su, items[ii]), len(su) - 1)
            hit = su[pos] == items[ii]
            bonus[ii[hit]] = w * sc[pos[hit]] / c.max()
        out["s"] = out["s"].to_numpy() + bonus
        return out[["playlist_id", "item", "s"]]
    n_inj, p = int(params.get("N", 3)), float(params.get("P", 35))
    thr = -(p - 0.5)
    add = []
    for pid, grp in out.groupby(pids):
        if ctx.scen.get(pid) not in scen:
            continue
        u, c = _cooc(ctx, pid, a, max_rows)
        if len(u) == 0:
            continue
        good = grp["item"].to_numpy()[grp["s"].to_numpy() > thr]
        keep = (c >= min_co) & ~np.isin(u, good)
        pick = u[keep][:n_inj]
        if len(pick):
            s = thr - np.arange(len(pick)) * 1e-3
            add.append(pd.DataFrame({"playlist_id": grp["playlist_id"].iloc[0], "item": pick, "s": s}))
    if add:
        out = pd.concat([out, *add], ignore_index=True)
    return out[["playlist_id", "item", "s"]]
