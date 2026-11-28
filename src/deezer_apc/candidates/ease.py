"""EASE (Steck 2019): closed-form linear autoencoder on the ``ease_top`` most popular tracks.

``G = X_k^T X_k + lambda I``, ``P = G^-1``, ``B = -P / diag(P)`` with a zero diagonal. A playlist's score
for track j is ``sum_{s in seeds} B[s, j]`` (seeds outside the top tracks are ignored). Cost: one dense
``ease_top x ease_top`` inversion (20,000 -> 1.6 GB float32, about a minute on the M4 Pro).
"""

from __future__ import annotations

import time

import numpy as np

from deezer_apc.candidates.base import SparseScores
from deezer_apc.candidates.context import Context
from deezer_apc.config import CandidateSettings
from deezer_apc.domain.types import Query
from deezer_apc.logging_utils import get_logger, memory_mb

log = get_logger(__name__)


class EASEGenerator:
    """Sum of EASE item-item weights from the seeds; sparse output over the EASE tracks."""

    name = "ease"
    positive_only = True
    static = False

    def __init__(self, ctx: Context, settings: CandidateSettings) -> None:
        start = time.perf_counter()
        top = ctx.pop_order[: settings.ease_top]
        self.items = np.sort(top[ctx.pop[top] > 0]).astype(np.int64)  # sorted -> SparseScores directly
        self.position = np.full(ctx.n_items, -1, np.int64)
        self.position[self.items] = np.arange(len(self.items))
        xk = ctx.Xc[:, self.items]
        gram = (xk.T @ xk).toarray().astype(np.float32)
        gram[np.diag_indices_from(gram)] += np.float32(settings.ease_lambda)
        inverse = np.linalg.inv(gram)
        del gram
        self.B = (inverse / -np.diag(inverse)).astype(np.float32)
        np.fill_diagonal(self.B, 0.0)
        log.info(
            "EASE on %s tracks, lambda %.0f (%.0fs, RSS %.0f MB)",
            f"{len(self.items):,}",
            settings.ease_lambda,
            time.perf_counter() - start,
            memory_mb(),
        )

    def prepare(self, queries: list[Query]) -> None:
        """Nothing to prepare."""

    def score(self, query: Query) -> SparseScores | None:
        """``None`` when no seed is among the EASE tracks."""
        pos = self.position[query.seeds] if len(query.seeds) else np.zeros(0, np.int64)
        pos = pos[pos >= 0]
        if len(pos) == 0:
            return None
        return SparseScores(self.items, self.B[pos].sum(axis=0))
