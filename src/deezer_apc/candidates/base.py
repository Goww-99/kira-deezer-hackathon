"""Generator protocol shared by every candidate generator ("scout").

A generator scores tracks for one playlist and returns either a dense vector over the whole catalogue, or a
:class:`SparseScores` (only the tracks it scored; every other track scores 0), or ``None`` when it has nothing
to say (e.g. a title generator on a playlist without title). Sparse output matters at real scale: ranking a
dense vector of 8 million tracks costs ~45 ms, a few thousand scored tracks ~0.1 ms. The builder keeps each
generator's top tracks and records every generator's score for every candidate.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

import numpy as np

from deezer_apc.domain.types import Playlists, Query


@dataclass(frozen=True, eq=False)
class SparseScores:
    """Scores for a subset of tracks; all other tracks score 0.

    Attributes:
        indices: (m,) int64 track indices, sorted ascending, unique.
        values: (m,) float32 scores.
    """

    indices: np.ndarray
    values: np.ndarray

    def gather(self, items: np.ndarray) -> np.ndarray:
        """Scores of ``items`` (0 for tracks not in ``indices``)."""
        if len(self.indices) == 0:
            return np.zeros(len(items), np.float32)
        pos = np.clip(np.searchsorted(self.indices, items), 0, len(self.indices) - 1)
        return np.where(self.indices[pos] == items, self.values[pos], 0).astype(np.float32)


Scores = np.ndarray | SparseScores


def gather(scores: Scores, items: np.ndarray) -> np.ndarray:
    """Scores of ``items`` from dense or sparse scores (float32)."""
    if isinstance(scores, SparseScores):
        return scores.gather(items)
    return scores[items].astype(np.float32)


class Generator(Protocol):
    """Interface of a candidate generator.

    Attributes:
        name: short key used in column names (``s_<name>``) and configs.
        positive_only: keep only tracks with score > 0 as candidates.
        static: the score does not depend on the query (the builder then computes its top tracks once).
    """

    name: str
    positive_only: bool
    static: bool

    def prepare(self, queries: list[Query]) -> None:
        """Optional batch work before scoring (e.g. encode all titles at once)."""

    def score(self, query: Query) -> Scores | None:
        """Dense (n_items,) float32 or sparse scores, higher = better, or ``None``."""


class GeneratorBase:
    """Convenience base: generators that need no batch preparation inherit the no-op :meth:`prepare`."""

    def prepare(self, queries: list[Query]) -> None:
        """Nothing to prepare (override for batch work)."""


def cap_rows(rows: np.ndarray, weights: np.ndarray, limit: int) -> tuple[np.ndarray, np.ndarray]:
    """Keep the ``limit`` neighbour rows with the highest weights (all rows if fewer)."""
    if len(rows) <= limit:
        return rows, weights
    keep = np.argpartition(-weights, limit - 1)[:limit]
    return rows[keep], weights[keep]


def make_queries(playlists: Playlists) -> list[Query]:
    """One :class:`Query` per playlist (requires ``playlists.scenarios``)."""
    if playlists.scenarios is None:
        raise ValueError("queries need scenarios (test input or validation split)")
    return [
        Query(i, playlists.tracks(i).astype(np.int64), str(playlists.titles[i]), playlists.scenarios[i])
        for i in range(len(playlists))
    ]
