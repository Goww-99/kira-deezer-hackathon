"""pop_tail: rerank only the tail (rank >= K) by adding w * z-score of log1p(popularity).

Popular tracks are hidden more often, so popular rows from ranks ~51-150 move into ranks K..50.
The top K rows keep their exact scores; tail rows are re-scored strictly below the top K.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

NAME = "pop_tail"
GRID: list[dict] = [{"K": k, "w": w} for k in (20, 30, 40) for w in (2.0, 5.0, 10.0)] + [
    {"K": 45, "w": 1.0},  # conservative
]


def apply(frame: pd.DataFrame, ctx, params: dict) -> pd.DataFrame:
    """Return ``frame`` with tail rows (rank >= K within playlist) re-scored by s + w * z(log1p pop)."""
    k = int(params.get("K", 30))
    w = float(params.get("w", 5.0))
    df = frame[["playlist_id", "item", "s"]].sort_values(["playlist_id", "s"], ascending=[True, False])
    df = df.reset_index(drop=True)
    pid = df["playlist_id"].to_numpy()
    s = df["s"].to_numpy(np.float64, copy=True)
    rank = df.groupby("playlist_id", sort=False).cumcount().to_numpy()
    tail = rank >= k
    if w == 0.0 or not tail.any():
        return df
    items = df["item"].to_numpy(np.int64)
    lp = np.zeros(len(df), np.float64)
    ok = (items >= 0) & (items < len(ctx.pop))
    lp[ok] = np.log1p(ctx.pop[items[ok]].astype(np.float64))
    t = pd.DataFrame({"pid": pid[tail], "lp": lp[tail], "s": s[tail]})
    g = t.groupby("pid", sort=False)["lp"]
    mu = g.transform("mean").to_numpy()
    sd = g.transform("std", ddof=0).to_numpy()
    z = np.where(sd > 1e-9, (t["lp"].to_numpy() - mu) / np.where(sd > 1e-9, sd, 1.0), 0.0)
    t["new"] = t["s"].to_numpy() + w * z
    # keep the tail strictly below the top K: base = lowest top-K score of the playlist
    head_min = pd.Series(s[~tail]).groupby(pid[~tail]).min()
    base = t["pid"].map(head_min).fillna(np.inf).to_numpy()
    new_rank = t.groupby("pid", sort=False)["new"].rank(method="first", ascending=False).to_numpy()
    top_tail = t.groupby("pid", sort=False)["s"].transform("max").to_numpy()
    start = np.minimum(base - 1.0, top_tail)
    s[tail] = start - (new_rank - 1.0)
    df["s"] = s
    return df
