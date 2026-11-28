"""Ranker features for every (playlist, candidate) row of a level-2 candidate frame.

Everything is computed from what a test playlist provides (seeds, title presence, scenario) and from the
catalogue / training statistics -- never from ``label`` or hidden tracks. Train-only playlist columns
(``nb_tracks``, ...) are never used. Groups (vl6 found the playlist-song group the most useful):

==================  =================================================================================
generators          ``s_*`` / ``z_*`` (from level 2), ``r_*`` within-playlist rank, ``blend``,
                    ``n_gens_top50`` (generators ranking the track in their top 50), ``best_rank``
track               ``pop_train`` log training popularity, ``pop_meta`` (metadata rank, 1 = most popular
                    -> score), ``is_unranked``, ``emb_scale`` / ``has_emb``, ``aud_scale`` / ``has_aud``
playlist            ``n_seeds``, ``has_title``, ``scenario_code``, ``plist_pop``, ``plist_hom`` (mean
                    pairwise cosine of the seeds), ``aud_plist_hom``
playlist-song       ``artist_count`` / ``artist_share``, ``album_count`` / ``album_share``,
                    ``cos_mean`` / ``cos_max`` / ``cos_last`` (collaborative), ``fit`` = cos_mean - plist_hom,
                    ``aud_cos_mean`` / ``aud_cos_max``
==================  =================================================================================

Similarities are NaN when the candidate or every seed lacks an embedding (LightGBM / CatBoost handle NaN).
Rows of one playlist must be contiguous (as produced by the candidate builder).
"""

from __future__ import annotations

import time

import numpy as np
import pandas as pd

from deezer_apc.data.catalog import MISSING_CODE, Catalog
from deezer_apc.data.embeddings import Embeddings
from deezer_apc.domain.scenarios import EVALUATED_SCENARIOS
from deezer_apc.domain.types import ITEM, LABEL, PART, PLAYLIST_ID, SCENARIO, Playlists, rank_col, score_col
from deezer_apc.logging_utils import get_logger, memory_mb

log = get_logger(__name__)
TOP_RANK = 50
"""A generator 'recommends' a track when it ranks it in its top 50 (feature ``n_gens_top50``)."""
SCENARIO_CODE = {str(s): i for i, s in enumerate(EVALUATED_SCENARIOS)}
NON_FEATURES = frozenset({PLAYLIST_ID, ITEM, LABEL, PART, SCENARIO})
PAIR_COLUMNS = (
    "n_seeds",
    "has_title",
    "scenario_code",
    "plist_pop",
    "artist_count",
    "artist_share",
    "album_count",
    "album_share",
    "cos_mean",
    "cos_max",
    "cos_last",
    "plist_hom",
    "aud_cos_mean",
    "aud_cos_max",
    "aud_plist_hom",
)


def feature_columns(frame: pd.DataFrame) -> list[str]:
    """Every column used as a model input (ids, labels, part and the scenario string excluded)."""
    return [c for c in frame.columns if c not in NON_FEATURES and not c.startswith("_")]


def add_features(
    frame: pd.DataFrame,
    queries: Playlists,
    generators: list[str],
    pop: np.ndarray,
    catalog: Catalog,
    collab: Embeddings,
    audio: Embeddings | None,
) -> pd.DataFrame:
    """Add all feature columns to ``frame`` in place and return it.

    Args:
        frame: candidate frame (``playlist_id``, ``item``, ``s_<g>``; ``z_<g>`` and ``blend`` if present).
        queries: the playlists of the frame (seeds as items), validation queries or test input.
        generators: generator names (columns ``s_<name>``).
        pop: (n_items,) training popularity fitted on the same playlists as the generators
            (training minus validation for validation frames, all training for test frames).
        catalog, collab, audio: catalogue arrays and embeddings.
    """
    start = time.perf_counter()
    codes = pd.factorize(frame[PLAYLIST_ID].to_numpy())[0]
    _generator_features(frame, codes, generators)
    item = frame[ITEM].to_numpy()
    frame["pop_train"] = np.log1p(pop[item]).astype(np.float32)
    frame["pop_meta"] = catalog.popularity_score[item]
    frame["is_unranked"] = catalog.is_unranked[item].astype(np.int8)
    frame["emb_scale"] = collab.scale[item]
    frame["has_emb"] = collab.has[item].astype(np.int8)
    frame["aud_scale"] = audio.scale[item] if audio is not None else np.float32(np.nan)
    frame["has_aud"] = audio.has[item].astype(np.int8) if audio is not None else np.int8(0)
    for name, values in _pair_features(frame, queries, pop, catalog, collab, audio).items():
        frame[name] = values
    frame["fit"] = (frame["cos_mean"] - frame["plist_hom"]).astype(np.float32)
    log.info(
        "features: %d columns for %s rows (%.0fs, RSS %.0f MB)",
        len(feature_columns(frame)),
        f"{len(frame):,}",
        time.perf_counter() - start,
        memory_mb(),
    )
    return frame


def _generator_features(frame: pd.DataFrame, codes: np.ndarray, generators: list[str]) -> None:
    others = [g for g in generators if g != "pop"]
    in_top = np.zeros(len(frame), np.int16)
    best = np.full(len(frame), np.inf, np.float32)
    for g in generators:
        scores = frame[score_col(g)].to_numpy()
        ranks = within_rank(codes, scores)
        frame[rank_col(g)] = ranks
        if g in others:
            active = (ranks < TOP_RANK) & (scores != 0)
            in_top += active
            best = np.minimum(best, np.where(scores != 0, ranks, np.inf))
    frame["n_gens_top50"] = in_top
    frame["best_rank"] = np.where(np.isfinite(best), best, np.nan).astype(np.float32)


def within_rank(codes: np.ndarray, values: np.ndarray) -> np.ndarray:
    """(n,) float32 0-based descending rank of ``values`` inside each group of ``codes``."""
    order = np.lexsort((-values, codes))
    c = codes[order]
    starts = np.r_[0, np.flatnonzero(np.diff(c)) + 1] if len(c) else np.zeros(0, int)
    sorted_rank = np.arange(len(c)) - np.repeat(starts, np.diff(np.r_[starts, len(c)]))
    rank = np.empty(len(c), np.float32)
    rank[order] = sorted_rank
    return rank


def _pair_features(frame, queries, pop, catalog, collab, audio) -> dict[str, np.ndarray]:
    n = len(frame)
    cols = {c: np.full(n, np.nan, np.float32) for c in PAIR_COLUMNS}
    pid = frame[PLAYLIST_ID].to_numpy()
    item = frame[ITEM].to_numpy()
    starts = np.r_[0, np.flatnonzero(pid[1:] != pid[:-1]) + 1] if n else np.zeros(0, int)
    ends = np.r_[starts[1:], n]
    row_of = pd.Index(queries.ids).get_indexer(pid[starts])
    if (row_of < 0).any():
        raise ValueError("frame contains playlists that are not in the queries")
    for a, b, q in zip(starts, ends, row_of, strict=True):
        seeds = queries.tracks(int(q)).astype(np.int64)
        cand = item[a:b]
        cols["n_seeds"][a:b] = len(seeds)
        cols["has_title"][a:b] = float(queries.has_title[q])
        cols["scenario_code"][a:b] = SCENARIO_CODE.get(str(queries.scenarios[q]), -1)
        if len(seeds) == 0:
            continue
        cols["plist_pop"][a:b] = np.log1p(pop[seeds]).mean()
        _overlap(cols, "artist", a, b, catalog.artist[seeds], catalog.artist[cand], len(seeds))
        _overlap(cols, "album", a, b, catalog.album[seeds], catalog.album[cand], len(seeds))
        _similarity(cols, "", a, b, collab, seeds, cand, with_last=True)
        if audio is not None:
            _similarity(cols, "aud_", a, b, audio, seeds, cand, with_last=False)
    return cols


def _overlap(cols, name: str, a: int, b: int, seed_codes, cand_codes, n_seeds: int) -> None:
    seed_codes = seed_codes[seed_codes != MISSING_CODE]
    counts = np.zeros(b - a, np.float32)
    if len(seed_codes):
        uniq, cnt = np.unique(seed_codes, return_counts=True)
        pos = np.clip(np.searchsorted(uniq, cand_codes), 0, len(uniq) - 1)
        counts = np.where((uniq[pos] == cand_codes) & (cand_codes != MISSING_CODE), cnt[pos], 0)
    cols[f"{name}_count"][a:b] = counts
    cols[f"{name}_share"][a:b] = counts / n_seeds


def _similarity(cols, prefix: str, a: int, b: int, emb: Embeddings, seeds, cand, with_last: bool) -> None:
    seeds = seeds[emb.has[seeds]]
    if len(seeds) == 0:
        return
    seed_vectors = emb.vectors(seeds)
    sims = emb.vectors(cand) @ seed_vectors.T
    sims[~emb.has[cand]] = np.nan
    cols[f"{prefix}cos_mean"][a:b] = sims.mean(axis=1)
    cols[f"{prefix}cos_max"][a:b] = sims.max(axis=1)
    if with_last:
        cols["cos_last"][a:b] = sims[:, -1]
    if len(seeds) > 1:
        gram = seed_vectors @ seed_vectors.T
        cols[f"{prefix}plist_hom"][a:b] = (gram.sum() - np.trace(gram)) / (len(seeds) * (len(seeds) - 1))
