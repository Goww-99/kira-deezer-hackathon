"""Sequence-model candidates (``seq``): a trained sequence model's top tracks per playlist.

The model itself lives in ``sequence/`` (same layer, so it is not imported here): the pipeline hands over a
``topk(queries, k) -> (n, k)`` function (``-1`` = no track) through :class:`~deezer_apc.candidates.registry.
Resources`. All queries of a pool are scored in one batch in :meth:`prepare`; :meth:`score` returns a sparse,
rank-based score (1 for the best track down to ~0 for the k-th), so the blend sees a bounded, positive signal.
The model's raw scores reach the ranker separately as ``s_sasrec`` / ``c_sasrec`` features.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np

from deezer_apc.candidates.base import GeneratorBase, SparseScores
from deezer_apc.domain.types import Query

TopK = Callable[[list[Query], int], np.ndarray]


class SequenceGenerator(GeneratorBase):
    """Top ``k`` tracks of a sequence model per query (precomputed in :meth:`prepare`)."""

    positive_only = True
    static = False

    def __init__(self, topk: TopK, k: int, name: str = "seq") -> None:
        self.topk = topk
        self.k = k
        self.name = name
        self.table: dict[int, np.ndarray] = {}

    def prepare(self, queries: list[Query]) -> None:
        """Score every query at once (one batched model pass) and keep the top tracks by ``qid``."""
        items = self.topk(queries, self.k) if queries else np.zeros((0, self.k), np.int64)
        self.table = {q.qid: row for q, row in zip(queries, items, strict=True)}

    def score(self, query: Query) -> SparseScores | None:
        """Rank-based scores of the query's precomputed top tracks; ``None`` if it has none."""
        row = self.table.get(query.qid)
        if row is None:
            return None
        row = np.asarray(row, np.int64)
        row = row[row >= 0]
        if len(row) == 0:
            return None
        values = (1.0 - np.arange(len(row)) / len(row)).astype(np.float32)
        order = np.argsort(row, kind="stable")
        return SparseScores(row[order], values[order])
