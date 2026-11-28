"""Popularity generator: tracks contained in the most training playlists. Also the filler for empty slots."""

from __future__ import annotations

import numpy as np

from deezer_apc.candidates.context import Context
from deezer_apc.domain.types import Query


class PopularityGenerator:
    """Score = log(1 + number of training playlists containing the track); identical for every query."""

    name = "pop"
    positive_only = True
    static = True

    def __init__(self, ctx: Context) -> None:
        self._scores = np.log1p(ctx.pop).astype(np.float32)

    def prepare(self, queries: list[Query]) -> None:
        """Nothing to prepare."""

    def score(self, query: Query) -> np.ndarray:
        """Same vector for every playlist."""
        return self._scores
