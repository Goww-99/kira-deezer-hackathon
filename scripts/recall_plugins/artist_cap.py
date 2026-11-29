"""artist_cap: per-playlist artist diversity in the top window to raise Recall@50.

Walk each playlist's ranking (``s`` descending); the (cap+1)-th and later tracks of the same artist within the
first ``window`` rows are demoted by ``d`` positions, so the next-best other-artist tracks move up.
``cap = c`` or, when ``seed_aware``, ``c + (number of seeds by that artist)`` so artist-heavy playlists are
not punished. Missing artist (-1) is never capped. ``scen`` (optional list) restricts to some scenarios.
Fully vectorised (one sort + two groupby cumcounts); no Python loop over rows.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from deezer_apc.domain.types import ITEM, PLAYLIST_ID

from . import Ctx

NAME = "artist_cap"
GRID: list[dict] = [
    {"c": c, "d": d, "seed_aware": sa} for c in (3, 5, 8) for d in (10, 50) for sa in (True, False)
]


def _seed_artist_counts(pids: np.ndarray, ctx: Ctx) -> pd.DataFrame:
    """DataFrame[playlist_id, artist, n_seed] for the given playlists (vectorised over the offsets)."""
    q = np.array([ctx.qpos.get(str(p), -1) for p in pids], np.int64)
    ok = q >= 0
    pids, q = pids[ok], q[ok]
    off = np.asarray(ctx.queries.offsets, np.int64)
    lo, hi = off[q], off[q + 1]
    n = hi - lo
    if n.sum() == 0:
        return pd.DataFrame({PLAYLIST_ID: [], "artist": [], "n_seed": []})
    idx = np.repeat(lo - np.r_[0, np.cumsum(n)[:-1]], n) + np.arange(n.sum())
    items = np.asarray(ctx.queries.items)[idx]
    art = np.asarray(ctx.catalog.artist)[items].astype(np.int64)
    df = pd.DataFrame({PLAYLIST_ID: np.repeat(pids, n), "artist": art})
    df = df[df["artist"] >= 0]
    return df.groupby([PLAYLIST_ID, "artist"], sort=False).size().rename("n_seed").reset_index()


def apply(frame: pd.DataFrame, ctx: Ctx, params: dict) -> pd.DataFrame:
    """Demote over-represented artists in each playlist's top ``window`` rows by ``d`` positions."""
    c = int(params.get("c", 5))
    d = float(params.get("d", 50))
    window = int(params.get("window", 50))
    seed_aware = bool(params.get("seed_aware", False))
    scen = params.get("scen")

    out = frame[[PLAYLIST_ID, ITEM, "s"]].copy()
    out[PLAYLIST_ID] = out[PLAYLIST_ID].astype(str)
    out = out.sort_values([PLAYLIST_ID, "s"], ascending=[True, False], kind="stable").reset_index(drop=True)
    art = np.asarray(ctx.catalog.artist)[out[ITEM].to_numpy(np.int64)].astype(np.int64)
    out["artist"] = art
    rank = out.groupby(PLAYLIST_ID, sort=False).cumcount().to_numpy()
    k = out.groupby([PLAYLIST_ID, "artist"], sort=False).cumcount().to_numpy()

    cap = np.full(len(out), c, np.int64)
    if seed_aware:
        cnt = _seed_artist_counts(out[PLAYLIST_ID].unique(), ctx)
        if len(cnt):
            extra = out[[PLAYLIST_ID, "artist"]].merge(cnt, on=[PLAYLIST_ID, "artist"], how="left")["n_seed"]
            cap += extra.fillna(0).to_numpy(np.int64)

    hit = (rank < window) & (art >= 0) & (k >= cap)
    if scen is not None:
        allowed = {str(x) for x in scen}
        keep = [p for p in out[PLAYLIST_ID].unique() if ctx.scen.get(p) in allowed]
        hit &= out[PLAYLIST_ID].isin(keep).to_numpy(bool)
    s = out["s"].to_numpy(np.float64).copy()
    s[hit] -= d
    out["s"] = s
    return out[[PLAYLIST_ID, ITEM, "s"]]
