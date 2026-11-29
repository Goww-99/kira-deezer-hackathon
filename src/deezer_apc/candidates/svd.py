"""PureSVD generator: truncated SVD of the playlist x track matrix on the ``svd_top`` most popular tracks.

``X_k ~ U S V^T`` with ``svd_factors`` components (randomized SVD, ``svd_iter`` power iterations). A playlist
is folded in from its seeds (``q = sum of the seeds' rows of V``) and every track scores ``V q``. A classic
strong baseline on playlist data (Cremonesi et al. 2010) that finds tracks the neighbourhood generators miss;
used here in place of ALS (no extra dependency).
"""

from __future__ import annotations

import time

import numpy as np

from deezer_apc.candidates.base import GeneratorBase, SparseScores
from deezer_apc.candidates.context import Context
from deezer_apc.config import CandidateSettings
from deezer_apc.domain.types import Query
from deezer_apc.logging_utils import get_logger, memory_mb

log = get_logger(__name__)


class PureSVDGenerator(GeneratorBase):
    """Latent-factor scores over the ``svd_top`` most popular tracks (sparse output)."""

    name = "svd"
    positive_only = True
    static = False

    def __init__(self, ctx: Context, settings: CandidateSettings, seed: int = 0) -> None:
        from sklearn.utils.extmath import randomized_svd

        start = time.perf_counter()
        top = ctx.pop_order[: settings.svd_top]
        self.items = np.sort(top[ctx.pop[top] > 0]).astype(np.int64)
        self.position = np.full(ctx.n_items, -1, np.int64)
        self.position[self.items] = np.arange(len(self.items))
        k = max(1, min(settings.svd_factors, len(self.items) - 1, ctx.X.shape[0] - 1))
        _, _, vt = randomized_svd(
            ctx.Xc[:, self.items].astype(np.float32), k, n_iter=settings.svd_iter, random_state=seed
        )
        self.V = np.ascontiguousarray(vt.T, dtype=np.float32)  # (n_svd_items, k)
        log.info(
            "PureSVD: %s tracks x %d factors (%.0fs, RSS %.0f MB)",
            f"{len(self.items):,}",
            k,
            time.perf_counter() - start,
            memory_mb(),
        )

    def score(self, query: Query) -> SparseScores | None:
        """``None`` when no seed is among the SVD tracks."""
        pos = self.position[query.seeds] if len(query.seeds) else np.zeros(0, np.int64)
        pos = pos[pos >= 0]
        if len(pos) == 0:
            return None
        return SparseScores(self.items, (self.V @ self.V[pos].sum(axis=0)).astype(np.float32))
