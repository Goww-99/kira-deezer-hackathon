"""Embedding kNN: tracks closest to the (weighted) centroid of the seeds' embeddings.

Searchable tracks: the ``emb_top`` most popular training tracks that have an embedding. In ordered scenarios
later seeds weigh more (linear from ``emb_recency_min`` to 1). With ``center=True`` (audio) the mean vector of
the searchable tracks is subtracted before normalising: raw Deezer audio vectors share one dominant direction
(median cosine ~0.92 between random tracks), which would otherwise make every track look similar.
"""

from __future__ import annotations

import numpy as np

from deezer_apc.candidates.base import SparseScores
from deezer_apc.candidates.context import Context
from deezer_apc.config import CandidateSettings
from deezer_apc.data.embeddings import Embeddings, l2_normalise
from deezer_apc.domain.types import Query


class EmbeddingKNNGenerator:
    """Cosine similarity to the seed centroid; sparse output over the searchable tracks."""

    positive_only = True
    static = False

    def __init__(
        self, ctx: Context, emb: Embeddings, settings: CandidateSettings, name: str, center: bool = False
    ) -> None:
        self.name = name
        self.recency_min = settings.emb_recency_min
        seen = ctx.pop_order[ctx.pop[ctx.pop_order] > 0]
        chosen = seen[emb.has[seen]][: settings.emb_top]
        self.items = np.sort(chosen).astype(np.int64)
        vectors = emb.vectors(self.items)
        self.mean = vectors.mean(axis=0) if center and len(vectors) else np.zeros(emb.dim, np.float32)
        self.matrix = l2_normalise(vectors - self.mean)[0]
        self.emb = emb

    def prepare(self, queries: list[Query]) -> None:
        """Nothing to prepare."""

    def score(self, query: Query) -> SparseScores | None:
        """``None`` when no seed has an embedding."""
        seeds = query.seeds[self.emb.has[query.seeds]] if len(query.seeds) else query.seeds
        if len(seeds) == 0 or len(self.items) == 0:
            return None
        if query.ordered and len(seeds) > 1:
            weights = np.linspace(self.recency_min, 1.0, len(seeds), dtype=np.float32)
        else:
            weights = np.ones(len(seeds), np.float32)
        seed_vectors = l2_normalise(self.emb.vectors(seeds) - self.mean)[0]
        centroid = (seed_vectors * weights[:, None]).sum(axis=0)
        norm = np.linalg.norm(centroid)
        if norm == 0:
            return None
        return SparseScores(self.items, np.maximum(self.matrix @ (centroid / norm), 0).astype(np.float32))
