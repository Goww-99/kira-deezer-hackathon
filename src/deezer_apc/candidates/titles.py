"""Title generators.

* :class:`TitleExactGenerator` (level 1): training playlists with exactly the same normalised title vote
  for their tracks. Score = count / (playlists with that title + ``title_smoothing``), so a title seen once
  does not dominate a title seen a thousand times.
* Title encoder (multilingual sentence model, TF-IDF fallback): level 2 (M4).
"""

from __future__ import annotations

import numpy as np

from deezer_apc.candidates.base import SparseScores
from deezer_apc.candidates.context import Context
from deezer_apc.domain.types import Query


class TitleExactGenerator:
    """Smoothed frequency of each track among training playlists with the same normalised title."""

    name = "title"
    positive_only = True
    static = False

    def __init__(self, ctx: Context, smoothing: float) -> None:
        self.ctx = ctx
        self.smoothing = smoothing

    def prepare(self, queries: list[Query]) -> None:
        """Nothing to prepare."""

    def score(self, query: Query) -> SparseScores | None:
        """``None`` when the playlist has no title or the title never appears in training."""
        row = self.ctx.title_index.get(query.title) if query.title else None
        if row is None:
            return None
        counts = self.ctx.title_counts
        start, end = counts.indptr[row], counts.indptr[row + 1]
        values = counts.data[start:end] / (self.ctx.title_size[row] + self.smoothing)
        return SparseScores(counts.indices[start:end].astype(np.int64), values.astype(np.float32))
