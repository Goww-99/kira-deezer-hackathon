"""Artist generator: the most popular training tracks of the seeds' artists (by ``artist_id``).

Score of a track = (number of seeds by its artist) x log(1 + training popularity). At most ``artist_top``
tracks are kept per artist.
"""

from __future__ import annotations

import numpy as np

from deezer_apc.candidates.base import SparseScores
from deezer_apc.candidates.context import Context
from deezer_apc.config import CandidateSettings
from deezer_apc.data.catalog import MISSING_CODE
from deezer_apc.domain.types import Query


class ArtistGenerator:
    """Popular tracks of the artists already in the playlist."""

    name = "artist"
    positive_only = True
    static = False

    def __init__(self, ctx: Context, artist: np.ndarray, settings: CandidateSettings) -> None:
        self.artist = artist
        seen = np.flatnonzero((ctx.pop > 0) & (artist != MISSING_CODE))
        order = seen[np.lexsort((-ctx.pop[seen], artist[seen]))]  # by artist, then most popular first
        groups = artist[order]
        starts = np.r_[0, np.flatnonzero(np.diff(groups)) + 1]
        rank = np.arange(len(order)) - np.repeat(starts, np.diff(np.r_[starts, len(order)]))
        keep = rank < settings.artist_top
        self.tracks = order[keep].astype(np.int64)
        self.values = np.log1p(ctx.pop[self.tracks]).astype(np.float32)
        kept_groups = groups[keep]
        self.artists, first = np.unique(kept_groups, return_index=True)
        self.bounds = np.r_[first, len(kept_groups)]

    def prepare(self, queries: list[Query]) -> None:
        """Nothing to prepare."""

    def score(self, query: Query) -> SparseScores | None:
        """``None`` when no seed artist has training tracks."""
        if len(query.seeds) == 0:
            return None
        arts, counts = np.unique(self.artist[query.seeds], return_counts=True)
        pos = np.searchsorted(self.artists, arts)
        ok = (pos < len(self.artists)) & (self.artists[np.minimum(pos, len(self.artists) - 1)] == arts)
        if not ok.any():
            return None
        idx, vals = [], []
        for p, c in zip(pos[ok], counts[ok], strict=True):
            a, b = self.bounds[p], self.bounds[p + 1]
            idx.append(self.tracks[a:b])
            vals.append(self.values[a:b] * np.float32(c))
        indices, values = np.concatenate(idx), np.concatenate(vals)
        order = np.argsort(indices, kind="stable")  # distinct artists -> distinct tracks
        return SparseScores(indices[order], values[order])
