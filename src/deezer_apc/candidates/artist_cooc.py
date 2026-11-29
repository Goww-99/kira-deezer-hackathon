"""Related-artist generator (``artist_cooc``): top tracks of artists co-occurring with the seeds' artists.

The ``artist`` generator only proposes the seeds' *own* artists. This one ranks other artists with
:class:`~deezer_apc.domain.artist_affinity.ArtistAffinity` (playlist-level artist co-occurrence, much
denser than track co-occurrence), keeps the ``artist_cooc_k`` best and proposes each one's
``artist_cooc_tracks`` most played training tracks, scored ``affinity(artist) * log(1 + pop(track))``.
The seeds' own artists are scaled by ``artist_cooc_self`` (the ``artist`` generator already covers them).
"""

from __future__ import annotations

import numpy as np

from deezer_apc.candidates.base import GeneratorBase, SparseScores
from deezer_apc.candidates.context import Context
from deezer_apc.config import CandidateSettings
from deezer_apc.data.catalog import MISSING_CODE
from deezer_apc.domain.artist_affinity import ArtistAffinity
from deezer_apc.domain.grouping import positions_in_runs
from deezer_apc.domain.types import Query


def artist_affinity(ctx: Context, artist: np.ndarray, settings: CandidateSettings) -> ArtistAffinity:
    """The affinity model of a fitted context (same weighting as the track co-occurrence generator)."""
    return ArtistAffinity(
        ctx.X, ctx.plen, artist, settings.cooc_a, settings.cooc_b, settings.cooc_c, settings.knn_max_rows
    )


class ArtistCoocGenerator(GeneratorBase):
    """Top tracks of the artists most related to the playlist's artists."""

    name = "artist_cooc"
    positive_only = True
    static = False

    def __init__(self, ctx: Context, artist: np.ndarray, settings: CandidateSettings) -> None:
        self.artist = artist
        self.k = settings.artist_cooc_k
        self.self_weight = np.float32(settings.artist_cooc_self)
        self.affinity = artist_affinity(ctx, artist, settings)
        seen = np.flatnonzero((ctx.pop > 0) & (artist != MISSING_CODE))
        order = seen[np.lexsort((-ctx.pop[seen], artist[seen]))]  # by artist, most played first
        groups = artist[order]
        keep = positions_in_runs(groups) < settings.artist_cooc_tracks
        self.tracks = order[keep].astype(np.int64)
        self.values = np.log1p(ctx.pop[self.tracks]).astype(np.float32)
        kept = groups[keep]
        self.artists, first = np.unique(kept, return_index=True)
        self.bounds = np.r_[first, len(kept)]

    def score(self, query: Query) -> SparseScores | None:
        """``None`` without seeds or when no related artist has training tracks."""
        if len(query.seeds) == 0:
            return None
        seed_artists = self.artist[query.seeds]
        scores = self.affinity.scores(seed_artists)
        if scores is None:
            return None
        own = np.unique(seed_artists[seed_artists >= 0])
        scores[own] *= self.self_weight
        pos = np.searchsorted(self.artists, np.arange(len(scores)))
        has_tracks = np.zeros(len(scores), bool)
        inside = pos < len(self.artists)
        has_tracks[inside] = self.artists[pos[inside]] == np.arange(len(scores))[inside]
        cand = np.flatnonzero((scores > 0) & has_tracks)
        if len(cand) == 0:
            return None
        if len(cand) > self.k:
            cand = cand[np.argpartition(-scores[cand], self.k - 1)[: self.k]]
        idx, vals = [], []
        for art in cand:
            p = pos[art]
            a, b = self.bounds[p], self.bounds[p + 1]
            idx.append(self.tracks[a:b])
            vals.append(self.values[a:b] * scores[art])
        indices, values = np.concatenate(idx), np.concatenate(vals)
        order = np.argsort(indices, kind="stable")  # distinct artists -> distinct tracks
        return SparseScores(indices[order], values[order].astype(np.float32))
