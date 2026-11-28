"""RP3beta (Paudel et al. 2017): a 3-step random walk track -> playlist -> track with popularity damping.

From each seed s the walker moves to a playlist containing s (probability ``1 / pop(s) ** alpha`` per
playlist), then to one of its tracks (``1 / len(playlist)``); the arrival probability of track j is
divided by ``pop(j) ** beta``. Strong on the Spotify Million Playlist Dataset and complementary to EASE.
Neighbour playlists are capped at ``knn_max_rows`` (highest walk weight kept).
"""

from __future__ import annotations

import numpy as np

from deezer_apc.candidates.base import GeneratorBase, cap_rows
from deezer_apc.candidates.context import Context
from deezer_apc.config import CandidateSettings
from deezer_apc.domain.types import Query


class RP3BetaGenerator(GeneratorBase):
    """Random-walk scores with ``rp3_alpha`` (seed degree) and ``rp3_beta`` (target popularity) damping."""

    name = "rp3"
    positive_only = True
    static = False

    def __init__(self, ctx: Context, settings: CandidateSettings) -> None:
        self.ctx = ctx
        self.max_rows = settings.knn_max_rows
        safe = np.maximum(ctx.pop, 1.0)
        self.step1 = (safe**-settings.rp3_alpha).astype(np.float32)
        self.damp = (safe**-settings.rp3_beta).astype(np.float32)
        self.damp[ctx.pop == 0] = 0.0
        self.inv_len = (1.0 / np.maximum(ctx.plen, 1.0)).astype(np.float32)

    def score(self, query: Query) -> np.ndarray | None:
        """``None`` without seeds known to the training playlists."""
        if len(query.seeds) == 0:
            return None
        sub = self.ctx.Xc[:, query.seeds]
        if sub.nnz == 0:
            return None
        seed_weight = np.repeat(self.step1[query.seeds], np.diff(sub.indptr))
        rows, inverse = np.unique(sub.indices, return_inverse=True)
        weights = (np.bincount(inverse, weights=seed_weight) * self.inv_len[rows]).astype(np.float32)
        rows, weights = cap_rows(rows, weights, self.max_rows)
        return np.asarray(self.ctx.X[rows].T @ weights).ravel().astype(np.float32) * self.damp
