"""Artist affinity: which artists co-occur in playlists with a playlist's seed artists.

Track co-occurrence is sparse for tail tracks; artist co-occurrence is much denser, so it reaches related
tracks the track-level models miss. ``Xa`` is the binary playlist x artist matrix (playlist contains a track
by that artist). For a query, the playlists containing any seed artist vote for their artists, weighted like
the track co-occurrence generator (``count ** b / length ** a``, at most ``max_rows`` playlists), and artists
present in many playlists are damped by ``1 / (pop ** c + 1)``. No artist x artist matrix is built.
"""

from __future__ import annotations

import numpy as np
import scipy.sparse as sp


class ArtistAffinity:
    """Query-time artist scores from playlist-level artist co-occurrence."""

    def __init__(
        self,
        X: sp.csr_matrix,
        plen: np.ndarray,
        artist: np.ndarray,
        a: float,
        b: float,
        c: float,
        max_rows: int,
    ) -> None:
        artist = np.asarray(artist)
        valid = np.flatnonzero(artist >= 0)
        self.n_artists = int(artist.max(initial=-1)) + 1
        onehot = sp.csr_matrix(
            (np.ones(len(valid), np.float32), (valid, artist[valid])),
            shape=(X.shape[1], max(self.n_artists, 1)),
        )
        xa = (X @ onehot).tocsr()
        xa.data[:] = 1.0
        self.Xa = xa.astype(np.float32)
        self.Xac = self.Xa.tocsc()
        self.plen = np.asarray(plen, np.float32)
        self.a, self.b, self.max_rows = a, b, max_rows
        art_pop = np.asarray(self.Xa.sum(axis=0)).ravel()
        self.damp = (1.0 / (art_pop**c + 1.0)).astype(np.float32)

    def scores(self, seed_artists: np.ndarray) -> np.ndarray | None:
        """(n_artists,) affinity of every artist to these seed artists; ``None`` if none is known."""
        arts = np.unique(np.asarray(seed_artists)[np.asarray(seed_artists) >= 0])
        if len(arts) == 0:
            return None
        rows, counts = np.unique(self.Xac[:, arts].indices, return_counts=True)
        if len(rows) == 0:
            return None
        weights = counts.astype(np.float32) ** self.b / np.maximum(self.plen[rows], 1.0) ** self.a
        if len(rows) > self.max_rows:
            keep = np.argpartition(-weights, self.max_rows - 1)[: self.max_rows]
            rows, weights = rows[keep], weights[keep]
        return np.asarray(self.Xa[rows].T @ weights).ravel().astype(np.float32) * self.damp
