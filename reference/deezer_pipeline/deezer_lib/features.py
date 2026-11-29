"""Features for the learned ranker (notebooks 3 and 4).

Input: a candidate frame from generators.build_candidates (columns s_<generator>).
Output: the same frame with extra columns. Groups of features:

1. generator ranks and z-scores inside the playlist      (how each scout ranked it)
2. track features: popularity, song homogeneity          (what kind of track it is)
3. playlist features: n_seeds, has_title, homogeneity    (what kind of playlist it is)
4. playlist-song features: artist share, embedding cosines to seeds, "fit"
   -> the group vl6 found most useful.
"""
from __future__ import annotations

import time

import numpy as np
import pandas as pd

from .common import Data, SCENARIOS, log
from .generators import rank_within, add_zscores

SCEN_CODE = {s[0]: i for i, s in enumerate(SCENARIOS)}


def add_features(frame: pd.DataFrame, queries: pd.DataFrame, data: Data, ctx: dict,
                 gen_names: list[str]) -> pd.DataFrame:
    """ctx = Context.export() from the context the generators were fitted on (pop, song_hom, ...)."""
    t0 = time.time()
    f = frame
    # 1. ranks and z-scores per generator
    for n in gen_names:
        f[f"r_{n}"] = rank_within(f, f"s_{n}").astype(np.float32)
    if not all(f"z_{n}" in f for n in gen_names):
        add_zscores(f, gen_names)
    no_pop = [n for n in gen_names if n != "pop"]
    f["n_gens_top50"] = sum(((f[f"r_{n}"] < 50) & (f[f"s_{n}"] != 0)).astype(np.int8) for n in no_pop)
    f["best_rank"] = f[[f"r_{n}" for n in no_pop]].min(axis=1) if no_pop else 0

    # 2. track features
    item = f["item"].to_numpy()
    f["pop_train"] = np.log1p(ctx["pop"][item]).astype(np.float32)
    f["pop_meta"] = np.log1p(data.pop_rank_meta[item]).astype(np.float32)
    f["song_hom"] = ctx["song_hom"][item]
    if "song_hom_aud" in ctx:
        f["song_hom_aud"] = ctx["song_hom_aud"][item]

    # 3 + 4. playlist and playlist-song features, one playlist block at a time
    q = queries.set_index("playlist_id")
    pid = f["playlist_id"].to_numpy()
    starts = np.r_[0, np.flatnonzero(pid[1:] != pid[:-1]) + 1]
    ends = np.r_[starts[1:], len(pid)]
    n = len(f)
    cols = {c: np.zeros(n, np.float32) for c in
            ["n_seeds", "has_title", "scenario_code", "artist_share", "artist_count",
             "cos_mean", "cos_max", "cos_last", "plist_hom", "fit", "plist_pop"]}
    has_aud = data.aud is not None
    if has_aud:
        for c in ["aud_cos_mean", "aud_cos_max", "aud_plist_hom"]:
            cols[c] = np.zeros(n, np.float32)

    for a, b in zip(starts, ends):
        r = q.loc[pid[a]]
        seeds = np.asarray(r["seeds"], np.int64)
        cand = item[a:b]
        cols["n_seeds"][a:b] = len(seeds)
        cols["has_title"][a:b] = float(bool(r["title_n"]))
        cols["scenario_code"][a:b] = SCEN_CODE.get(r["scenario"], -1)
        if len(seeds) == 0:
            continue
        cols["plist_pop"][a:b] = np.log1p(ctx["pop"][seeds]).mean()
        # artist overlap
        sa, sc = np.unique(data.artist[seeds], return_counts=True)
        ca = data.artist[cand]
        pos = np.clip(np.searchsorted(sa, ca), 0, len(sa) - 1)
        cnt = np.where(sa[pos] == ca, sc[pos], 0)
        cols["artist_count"][a:b] = cnt
        cols["artist_share"][a:b] = cnt / len(seeds)
        # collaborative-embedding similarity to the seeds
        _cos_block(cols, a, b, data.emb, data.has_emb, seeds, cand, "")
        if has_aud:
            _cos_block(cols, a, b, data.aud, data.has_aud, seeds, cand, "aud_", last=False)
    for c, v in cols.items():
        f[c] = v
    f["fit"] = f["cos_mean"] - f["plist_hom"]
    log(f"features: {f.shape[1]} columns for {len(f):,} rows ({time.time() - t0:.0f}s)")
    return f


def _cos_block(cols, a, b, M, has, seeds, cand, prefix, last=True):
    s = seeds[has[seeds]]
    if len(s) == 0:
        return
    S = M[s]
    sims = M[cand] @ S.T
    cols[f"{prefix}cos_mean"][a:b] = sims.mean(1)
    cols[f"{prefix}cos_max"][a:b] = sims.max(1)
    if last:
        cols["cos_last"][a:b] = sims[:, -1]
    if len(s) > 1:
        G = S @ S.T
        hom = (G.sum() - np.trace(G)) / (len(s) * (len(s) - 1))
    else:
        hom = 1.0
    cols[f"{prefix}plist_hom"][a:b] = hom


NON_FEATURES = {"playlist_id", "item", "label", "part", "scenario"}  # the nb2 blend score IS used as a feature (as vl6 did)


def feature_columns(frame: pd.DataFrame) -> list[str]:
    return [c for c in frame.columns if c not in NON_FEATURES and not c.startswith("_")]
