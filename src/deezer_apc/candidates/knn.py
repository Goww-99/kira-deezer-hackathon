"""Neighbourhood generators with popularity damping (vl6, RecSys Challenge 2018 winner).

* :class:`ItemKNNGenerator`: item-item cosine between the seeds and every track, accumulated over the
  training playlists that contain a seed (each playlist row weighted by ``1/sqrt(pop(seed))``), then
  multiplied by ``1/sqrt(pop(track))`` (cosine) and ``pop(track) ** -(1 - item_knn_beta)`` (damping).
* :class:`UserKNNGenerator`: playlists sharing seeds vote for their tracks with weight
  ``shared_seeds / sqrt(len(playlist))``, times ``pop(track) ** -(1 - user_knn_beta)``.

Both cap the number of neighbour playlists at ``knn_max_rows`` (highest weights kept).
"""

from __future__ import annotations

import numpy as np

from deezer_apc.candidates.context import Context
from deezer_apc.candidates.cooccurrence import cap_rows
from deezer_apc.config import CandidateSettings
from deezer_apc.domain.types import Query


def _damping(pop: np.ndarray, beta: float, extra: np.ndarray | None = None) -> np.ndarray:
    safe = np.maximum(pop, 1.0)
    damp = safe ** -(1.0 - beta)
    if extra is not None:
        damp = damp * extra
    damp[pop == 0] = 0.0
    return damp.astype(np.float32)


class ItemKNNGenerator:
    """Item-item cosine kNN, popularity-damped."""

    name = "item_knn"
    positive_only = True
    static = False

    def __init__(self, ctx: Context, settings: CandidateSettings) -> None:
        self.ctx = ctx
        self.max_rows = settings.knn_max_rows
        self.inv_sqrt = (1.0 / np.sqrt(np.maximum(ctx.pop, 1.0))).astype(np.float32)
        self.damp = _damping(ctx.pop, settings.item_knn_beta, self.inv_sqrt)

    def prepare(self, queries: list[Query]) -> None:
        """Nothing to prepare."""

    def score(self, query: Query) -> np.ndarray | None:
        """``None`` without known seeds."""
        if len(query.seeds) == 0:
            return None
        sub = self.ctx.Xc[:, query.seeds]
        if sub.nnz == 0:
            return None
        col_weight = np.repeat(self.inv_sqrt[query.seeds], np.diff(sub.indptr))
        rows, inverse = np.unique(sub.indices, return_inverse=True)
        weights = np.bincount(inverse, weights=col_weight).astype(np.float32)
        rows, weights = cap_rows(rows, weights, self.max_rows)
        return np.asarray(self.ctx.X[rows].T @ weights).ravel().astype(np.float32) * self.damp


class UserKNNGenerator:
    """User-user (playlist-playlist) kNN, popularity-damped."""

    name = "user_knn"
    positive_only = True
    static = False

    def __init__(self, ctx: Context, settings: CandidateSettings) -> None:
        self.ctx = ctx
        self.max_rows = settings.knn_max_rows
        self.damp = _damping(ctx.pop, settings.user_knn_beta)

    def prepare(self, queries: list[Query]) -> None:
        """Nothing to prepare."""

    def score(self, query: Query) -> np.ndarray | None:
        """``None`` without known seeds."""
        if len(query.seeds) == 0:
            return None
        rows, counts = np.unique(self.ctx.Xc[:, query.seeds].indices, return_counts=True)
        if len(rows) == 0:
            return None
        weights = counts.astype(np.float32) / np.sqrt(np.maximum(self.ctx.plen[rows], 1.0))
        rows, weights = cap_rows(rows, weights, self.max_rows)
        return np.asarray(self.ctx.X[rows].T @ weights).ravel().astype(np.float32) * self.damp
