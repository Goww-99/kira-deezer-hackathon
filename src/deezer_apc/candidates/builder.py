"""Candidate pool: union of each generator's top tracks per playlist, with every generator's score.

Output frame (rows of one playlist contiguous, playlists in query order; see ``domain.types``):
``playlist_id`` (str), ``scenario`` (category), ``item`` (int32), ``s_<generator>`` (float32, 0 when the
generator returned nothing), ``label`` (int8, only when hidden tracks are given). Seed tracks never appear.
"""

from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np
import pandas as pd

from deezer_apc.candidates.base import Generator, Scores, SparseScores, gather, make_queries
from deezer_apc.config import CandidateSettings
from deezer_apc.domain.scenarios import EVALUATED_SCENARIOS
from deezer_apc.domain.types import ITEM, LABEL, PLAYLIST_ID, SCENARIO, Playlists, score_col
from deezer_apc.logging_utils import get_logger, memory_mb

log = get_logger(__name__)


@dataclass(frozen=True)
class CandidatePool:
    """Candidate frame plus per-generator recall counts.

    Attributes:
        frame: the candidate rows (see module docstring).
        generator_hits: ``{generator: (n_queries,) int}`` hidden tracks inside that generator's own top list
            (only when hidden tracks were given).
        pool_hits: (n_queries,) int hidden tracks anywhere in the pool (only with hidden tracks).
    """

    frame: pd.DataFrame
    generator_hits: dict[str, np.ndarray]
    pool_hits: np.ndarray | None


def build_candidates(
    generators: list[Generator],
    queries: Playlists,
    settings: CandidateSettings,
    hidden: tuple[np.ndarray, np.ndarray] | None = None,
    log_every: int = 2000,
) -> CandidatePool:
    """Build the candidate pool for every playlist in ``queries``.

    Args:
        generators: fitted generators.
        queries: test input or validation queries (seeds as items, scenarios set).
        settings: ``n_cand`` per generator, ``n_pop_cand`` for static (popularity) generators.
        hidden: optional ``(offsets, items)`` CSR of hidden tracks, to add ``label`` and recall counts.
        log_every: progress log interval (playlists); 0 = silent.
    """
    qs = make_queries(queries)
    for g in generators:
        g.prepare(qs)
    names = [g.name for g in generators]
    static_top = {g.name: _static_order(g, qs, settings) for g in generators if g.static}
    items, scores = [], {n: [] for n in names}
    hits = {n: np.zeros(len(qs), np.int32) for n in names}
    labels, counts = [], np.zeros(len(qs), np.int64)
    start = time.perf_counter()
    for i, q in enumerate(qs):
        dense = {g.name: g.score(q) for g in generators}
        tops = {}
        for g in generators:
            if dense[g.name] is None:
                continue
            k = settings.n_pop_cand if g.static else settings.n_cand
            if g.static:
                order = static_top[g.name]
                tops[g.name] = order[~np.isin(order, q.seeds)][:k]
            else:
                tops[g.name] = top_k(dense[g.name], k, q.seeds, g.positive_only)
        cand = np.unique(np.concatenate(list(tops.values()))) if tops else np.zeros(0, np.int64)
        items.append(cand.astype(np.int32))
        counts[i] = len(cand)
        for n in names:
            d = dense[n]
            scores[n].append(gather(d, cand) if d is not None else np.zeros(len(cand), np.float32))
        if hidden is not None:
            h = hidden[1][hidden[0][i] : hidden[0][i + 1]]
            labels.append(np.isin(cand, h).astype(np.int8))
            for n, top in tops.items():
                hits[n][i] = np.isin(top, h).sum()
        if log_every and (i + 1) % log_every == 0:
            log.info("  candidates %s/%s (%.0fs)", f"{i + 1:,}", f"{len(qs):,}", time.perf_counter() - start)
    frame = _assemble(queries, counts, items, scores, labels if hidden is not None else None)
    log.info(
        "candidates: %s rows, %.0f per playlist (%.0fs, RSS %.0f MB)",
        f"{len(frame):,}",
        len(frame) / max(len(qs), 1),
        time.perf_counter() - start,
        memory_mb(),
    )
    pool_hits = np.bincount(np.repeat(np.arange(len(qs)), counts), weights=frame[LABEL], minlength=len(qs))
    return CandidatePool(
        frame,
        hits if hidden is not None else {},
        pool_hits.astype(np.int32) if hidden is not None else None,
    )


def top_k(scores: Scores, k: int, exclude: np.ndarray, positive_only: bool) -> np.ndarray:
    """Indices of the ``k`` highest scores, best first, excluding ``exclude`` (and scores <= 0 if asked).

    Works on dense vectors and :class:`SparseScores`. For dense positive-only scores, only non-zero entries
    are ranked (much faster than partitioning the whole catalogue).
    """
    if isinstance(scores, SparseScores):
        idx, vals = scores.indices, scores.values
    elif positive_only:
        idx = np.flatnonzero(scores > 0)
        vals = scores[idx]
    else:
        idx, vals = None, scores
    want = min(k + len(exclude), len(vals))
    if want <= 0:
        return np.zeros(0, np.int64)
    part = np.argpartition(-vals, want - 1)[:want] if want < len(vals) else np.arange(len(vals))
    top = part if idx is None else idx[part]
    top_vals = vals[part]
    keep = ~np.isin(top, exclude) & np.isfinite(top_vals)
    if positive_only:
        keep &= top_vals > 0
    top, top_vals = top[keep], top_vals[keep]
    return top[np.argsort(-top_vals, kind="stable")[:k]].astype(np.int64)


def _static_order(g: Generator, queries: list, settings: CandidateSettings) -> np.ndarray:
    """Top tracks of a query-independent generator, long enough to survive removing any query's seeds."""
    max_seeds = max((len(q.seeds) for q in queries), default=0)
    scores = g.score(queries[0]) if queries else None
    if scores is None:
        return np.zeros(0, np.int64)
    return top_k(scores, settings.n_pop_cand + max_seeds, np.zeros(0, np.int64), g.positive_only)


def _assemble(queries, counts, items, scores, labels) -> pd.DataFrame:
    scen = pd.Categorical([str(s) for s in queries.scenarios])
    cols: dict[str, object] = {
        PLAYLIST_ID: np.repeat(queries.ids, counts),
        SCENARIO: scen.take(np.repeat(np.arange(len(queries)), counts)),
        ITEM: np.concatenate(items) if items else np.zeros(0, np.int32),
    }
    for n, parts in scores.items():
        cols[score_col(n)] = np.concatenate(parts) if parts else np.zeros(0, np.float32)
    if labels is not None:
        cols[LABEL] = np.concatenate(labels) if labels else np.zeros(0, np.int8)
    else:
        cols[LABEL] = np.zeros(int(counts.sum()), np.int8)
    return pd.DataFrame(cols)


def candidate_recall(pool: CandidatePool, queries: Playlists, n_hidden: np.ndarray) -> pd.DataFrame:
    """Mean share of hidden tracks found by each generator's top list and by the whole pool, per scenario."""
    if pool.pool_hits is None:
        raise ValueError("recall needs a pool built with hidden tracks")
    scen = pd.Series([str(s) for s in queries.scenarios], name="scenario")
    table = {n: pd.Series(h / n_hidden).groupby(scen).mean() for n, h in pool.generator_hits.items()}
    table["POOL"] = pd.Series(pool.pool_hits / n_hidden).groupby(scen).mean()
    frame = pd.DataFrame(table).round(4)
    order = [str(s) for s in EVALUATED_SCENARIOS if str(s) in frame.index]
    return frame.loc[order + [s for s in frame.index if s not in order]]
