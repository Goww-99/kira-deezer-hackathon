"""Artist features (with the ``artist_cooc`` generator): graded artist signal for every candidate row.

``art_aff``          affinity of the candidate's artist to the playlist's artists (artist co-occurrence,
                     :class:`~deezer_apc.domain.artist_affinity.ArtistAffinity`), divided by the playlist's
                     maximum: in [0, 1]; NaN when the playlist has no usable seed artist. Unlike
                     ``artist_share`` it is non-zero for artists that are *not* among the seeds.
``artist_pop_rank``  rank of the candidate among its artist's tracks by training popularity (0 = most played);
                     NaN when the artist is unknown.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from deezer_apc.domain.artist_affinity import ArtistAffinity
from deezer_apc.domain.grouping import positions_in_runs
from deezer_apc.domain.types import ITEM, PLAYLIST_ID, Playlists

ARTIST_COLUMNS = ("art_aff", "artist_pop_rank")


def artist_pop_rank(artist: np.ndarray, pop: np.ndarray) -> np.ndarray:
    """(n_items,) float32 popularity rank within the artist (0 = most played); NaN for unknown artists."""
    order = np.lexsort((-np.asarray(pop), artist))
    rank = np.empty(len(artist), np.float32)
    rank[order] = positions_in_runs(artist[order]).astype(np.float32)
    rank[np.asarray(artist) < 0] = np.nan
    return rank


def add_artist_features(
    frame: pd.DataFrame, queries: Playlists, affinity: ArtistAffinity, artist: np.ndarray, pop: np.ndarray
) -> None:
    """Add :data:`ARTIST_COLUMNS` to ``frame`` in place (rows of ``queries``' playlists)."""
    items = frame[ITEM].to_numpy()
    cand_artist = artist[items]
    out = np.full(len(frame), np.nan, np.float32)
    codes, uniques = pd.factorize(frame[PLAYLIST_ID].to_numpy())
    rows = pd.Index(queries.ids).get_indexer(uniques)
    if (rows < 0).any():
        raise ValueError("frame contains playlists that are not in the queries")
    order = np.argsort(codes, kind="stable")
    bounds = np.r_[0, np.cumsum(np.bincount(codes, minlength=len(uniques)))]
    for g, q in enumerate(rows):
        scores = affinity.scores(artist[queries.tracks(int(q))])
        if scores is None or scores.max() <= 0:
            continue
        sel = order[bounds[g] : bounds[g + 1]]
        arts = cand_artist[sel]
        vals = np.zeros(len(sel), np.float32)
        known = (arts >= 0) & (arts < len(scores))
        vals[known] = scores[arts[known]] / scores.max()
        out[sel] = vals
    frame[ARTIST_COLUMNS[0]] = out
    frame[ARTIST_COLUMNS[1]] = artist_pop_rank(artist, pop)[items]
