"""Co-occurrence generator: training playlists that share seeds vote for their other tracks.

For a query with seeds S, each training playlist p containing c_p >= 1 seeds gets weight
``c_p ** cooc_b / len(p) ** cooc_a`` (playlists sharing many seeds count more, long playlists less). A track's
score is the sum of the weights of the playlists containing it, times ``1 / (pop ** cooc_c + 1)`` (damps
globally popular tracks). At most ``knn_max_rows`` playlists (highest weights) are used per query.
"""

from __future__ import annotations

import numpy as np

from deezer_apc.candidates.context import Context
from deezer_apc.config import CandidateSettings
from deezer_apc.domain.types import Query


class CooccurrenceGenerator:
    """Playlist-overlap voting with length and popularity damping."""

    name = "cooc"
    positive_only = True
    static = False

    def __init__(self, ctx: Context, settings: CandidateSettings) -> None:
        self.ctx = ctx
        self.a, self.b = settings.cooc_a, settings.cooc_b
        self.max_rows = settings.knn_max_rows
        self.damp = (1.0 / (ctx.pop**settings.cooc_c + 1.0)).astype(np.float32)

    def prepare(self, queries: list[Query]) -> None:
        """Nothing to prepare."""

    def score(self, query: Query) -> np.ndarray | None:
        """``None`` without seeds or when no seed appears in training."""
        if len(query.seeds) == 0:
            return None
        rows, counts = np.unique(self.ctx.Xc[:, query.seeds].indices, return_counts=True)
        if len(rows) == 0:
            return None
        weights = counts.astype(np.float32) ** self.b / np.maximum(self.ctx.plen[rows], 1.0) ** self.a
        rows, weights = cap_rows(rows, weights, self.max_rows)
        return np.asarray(self.ctx.X[rows].T @ weights).ravel().astype(np.float32) * self.damp


def cap_rows(rows: np.ndarray, weights: np.ndarray, limit: int) -> tuple[np.ndarray, np.ndarray]:
    """Keep the ``limit`` rows with the highest weights (all rows if fewer)."""
    if len(rows) <= limit:
        return rows, weights
    keep = np.argpartition(-weights, limit - 1)[:limit]
    return rows[keep], weights[keep]
