"""Seed x candidate co-occurrence features: *why* a candidate fits *these* seeds (vl6's strongest group).

For each playlist block, ``M[c, s]`` = number of training playlists containing both candidate c and seed s
(over the playlists that contain at least one seed, at most ``max_rows`` of them, those with the most seeds
kept). From M:

==================  ===============================================================================
``co_max``          max over seeds of M (strongest single link)
``co_mean``         mean over seeds
``co_share``        share of seeds co-occurring at least once (broad vs one-seed support)
``co_last``         M with the last known seed (the hidden tracks follow the seeds)
``co_last3``        mean M over the last three known seeds
``co_sum_norm``     sum over seeds / sqrt(pop(candidate)) (cosine-like)
``lift_max``        log(1 + max over seeds of M * N / (pop(c) * pop(s))) (association beyond popularity)
``lift_mean``       log(1 + mean lift)
``same_album_last`` candidate on the same album as the last seed (albums are often played in order)
``same_artist_last`` candidate by the same artist as the last seed
==================  ===============================================================================

Seeds unknown to the training matrix are ignored; playlists without known seeds get NaN (0 for the flags).
Rows of one playlist must be contiguous. Only seeds and training statistics are used (no labels).
"""

from __future__ import annotations

import time

import numpy as np
import pandas as pd
import scipy.sparse as sp

from deezer_apc.data.catalog import MISSING_CODE, Catalog
from deezer_apc.domain.types import ITEM, PLAYLIST_ID, Playlists
from deezer_apc.logging_utils import get_logger

log = get_logger(__name__)
LAST_K = 3
PAIR_FEATURES = (
    "co_max",
    "co_mean",
    "co_share",
    "co_last",
    "co_last3",
    "co_sum_norm",
    "lift_max",
    "lift_mean",
    "same_album_last",
    "same_artist_last",
)


def add_pair_features(
    frame: pd.DataFrame,
    queries: Playlists,
    X: sp.csr_matrix,
    Xc: sp.csc_matrix,
    pop: np.ndarray,
    catalog: Catalog,
    max_rows: int,
    log_every: int = 5000,
) -> pd.DataFrame:
    """Add :data:`PAIR_FEATURES` to ``frame`` in place and return it.

    Args:
        frame: candidate frame (``playlist_id``, ``item``), rows of a playlist contiguous.
        queries: the playlists of the frame (seeds as items).
        X, Xc: the training playlist x track matrix (CSR and CSC) the generators were fitted on.
        pop: (n_items,) training popularity (column sums of X).
        catalog: album / artist codes.
        max_rows: cap on neighbour playlists per query.
    """
    start = time.perf_counter()
    n = len(frame)
    cols = {c: np.full(n, np.nan, np.float32) for c in PAIR_FEATURES}
    cols["same_album_last"][:] = 0
    cols["same_artist_last"][:] = 0
    pid = frame[PLAYLIST_ID].to_numpy()
    item = frame[ITEM].to_numpy().astype(np.int64)
    starts = np.r_[0, np.flatnonzero(pid[1:] != pid[:-1]) + 1] if n else np.zeros(0, int)
    ends = np.r_[starts[1:], n]
    rows_of = pd.Index(queries.ids).get_indexer(pid[starts])
    if (rows_of < 0).any():
        raise ValueError("frame contains playlists that are not in the queries")
    scratch = np.full(X.shape[1], -1, np.int64)
    n_playlists = float(X.shape[0])
    for b, (a, e, q) in enumerate(zip(starts, ends, rows_of, strict=True)):
        seeds = queries.tracks(int(q)).astype(np.int64)
        seeds = seeds[pop[seeds] > 0]
        if len(seeds) == 0:
            continue
        cand = item[a:e]
        counts = _cooccurrence(X, Xc, seeds, cand, scratch, max_rows)
        _fill(cols, a, e, counts, pop[cand].astype(np.float32), pop[seeds].astype(np.float32), n_playlists)
        last = seeds[-1]
        for code, name in ((catalog.album, "same_album_last"), (catalog.artist, "same_artist_last")):
            cols[name][a:e] = (code[cand] == code[last]) & (code[last] != MISSING_CODE)
        if log_every and (b + 1) % log_every == 0:
            log.info(
                "  pair features %s/%s playlists (%.0fs)",
                f"{b + 1:,}",
                f"{len(starts):,}",
                time.perf_counter() - start,
            )
    for name, values in cols.items():
        frame[name] = values
    log.info("pair features: %s rows (%.0fs)", f"{n:,}", time.perf_counter() - start)
    return frame


def _cooccurrence(X, Xc, seeds, cand, scratch, max_rows) -> np.ndarray:
    """(n_cand, n_seeds) co-occurrence counts over the (capped) playlists containing a seed."""
    sub = Xc[:, seeds]
    rows_all = sub.indices
    seed_col = np.repeat(np.arange(len(seeds)), np.diff(sub.indptr))
    rows, inverse = np.unique(rows_all, return_inverse=True)
    if len(rows) > max_rows:  # keep the playlists sharing the most seeds
        per_row = np.bincount(inverse)
        keep_rows = np.zeros(len(rows), bool)
        keep_rows[np.argpartition(-per_row, max_rows - 1)[:max_rows]] = True
        keep = keep_rows[inverse]
        new_index = np.cumsum(keep_rows) - 1
        rows, inverse, seed_col = rows[keep_rows], new_index[inverse[keep]], seed_col[keep]
    membership = sp.csr_matrix(
        (np.ones(len(inverse), np.float32), (inverse, seed_col)), shape=(len(rows), len(seeds))
    )
    xr = X[rows]
    scratch[cand] = np.arange(len(cand))
    col = scratch[xr.indices]
    scratch[cand] = -1
    hit = col >= 0
    row_id = np.repeat(np.arange(len(rows)), np.diff(xr.indptr))[hit]
    in_cand = sp.csr_matrix(
        (np.ones(int(hit.sum()), np.float32), (row_id, col[hit])), shape=(len(rows), len(cand))
    )
    return np.asarray((in_cand.T @ membership).toarray(), np.float32)


def _fill(cols, a, e, counts, pop_cand, pop_seed, n_playlists) -> None:
    cols["co_max"][a:e] = counts.max(axis=1)
    cols["co_mean"][a:e] = counts.mean(axis=1)
    cols["co_share"][a:e] = (counts > 0).mean(axis=1)
    cols["co_last"][a:e] = counts[:, -1]
    cols["co_last3"][a:e] = counts[:, -LAST_K:].mean(axis=1)
    cols["co_sum_norm"][a:e] = counts.sum(axis=1) / np.sqrt(np.maximum(pop_cand, 1.0))
    lift = counts * n_playlists / (np.maximum(pop_cand, 1.0)[:, None] * pop_seed[None, :])
    cols["lift_max"][a:e] = np.log1p(lift.max(axis=1))
    cols["lift_mean"][a:e] = np.log1p(lift.mean(axis=1))
