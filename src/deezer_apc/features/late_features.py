"""Late features (``plus.late_features``): extra ranker columns added to *saved* level-5 frames, no rebuild.

Computed from a context of training playlists that never contains the playlists being scored (validation and
ranker-split rows: training minus both splits; test rows: the full training set), like the SASRec features.

``art_aff`` / ``artist_pop_rank``  related-artist affinity and rank within the artist
                                   (see :mod:`deezer_apc.features.artist_features`)
``album_pop_rank``                 rank of the candidate among its album's tracks by training popularity
``trans1_last``                    training playlists in which the candidate comes right after the last seed
``trans5_last``                    ... within the 5 positions after the last seed
``trans5_last3``                   mean of ``trans5`` over the last three seeds
``fwd_share``                      share of the candidate's co-occurrences with the last seed (within 5
                                   positions) where it comes *after* it (NaN when it never comes near it)

Transitions are NaN for scenarios without an ordered prefix (``title_only``, ``title_25rand``), and the
existing ``*_last`` features (``co_last``, ``co_last3``, ``cos_last``, ``same_album_last``,
``same_artist_last``) are set to NaN for ``title_25rand``: its seeds are a random sample, so "the last seed"
means nothing there. Counts use at most ``TRANSITION_CAP`` occurrences of a seed (the first ones in training
order) to bound the time.
"""

from __future__ import annotations

from functools import lru_cache

import numpy as np
import pandas as pd
import scipy.sparse as sp

from deezer_apc.domain.artist_affinity import ArtistAffinity
from deezer_apc.domain.scenarios import Scenario
from deezer_apc.domain.types import ITEM, PLAYLIST_ID, Playlists
from deezer_apc.features.artist_features import ARTIST_COLUMNS, add_artist_features, artist_pop_rank

LATE_COLUMNS = (
    *ARTIST_COLUMNS,
    "album_pop_rank",
    "trans1_last",
    "trans5_last",
    "trans5_last3",
    "fwd_share",
)
LAST_COLUMNS = ("co_last", "co_last3", "cos_last", "same_album_last", "same_artist_last")
WINDOW = 5
TRANSITION_CAP = 20_000
COUNTS_CACHE = 2_048  # seeds whose transition counts are kept (popular seeds repeat; bounded memory)
UNORDERED = {str(Scenario.TITLE_ONLY), str(Scenario.TITLE_25RAND)}


class LateFeatures:
    """Fitted on training playlists that exclude the scored playlists; :meth:`add` fills one frame."""

    def __init__(
        self,
        fit: Playlists,
        n_items: int,
        artist: np.ndarray,
        album: np.ndarray,
        cooc: tuple[float, float, float, int],
    ) -> None:
        items = fit.items.astype(np.int64)
        offsets = fit.offsets.astype(np.int64)
        lengths = np.diff(offsets)
        X = sp.csr_matrix((np.ones(len(items), np.float32), items, offsets), shape=(len(lengths), n_items))
        self.artist = np.asarray(artist)
        self.pop = np.bincount(items, minlength=n_items).astype(np.float32)
        self.affinity = ArtistAffinity(X, lengths.astype(np.float32), self.artist, *cooc)
        self.album_rank = artist_pop_rank(np.asarray(album), self.pop)
        self.items = items
        self.row_end = np.repeat(offsets[1:], lengths)  # end of the playlist of each occurrence
        self.row_start = np.repeat(offsets[:-1], lengths)
        self.occ = np.argsort(items, kind="stable")  # occurrences grouped by track
        self.occ_bounds = np.r_[0, np.cumsum(np.bincount(items, minlength=n_items))]
        self._cached_counts = lru_cache(maxsize=COUNTS_CACHE)(self._counts)

    def add(self, frame: pd.DataFrame, queries: Playlists) -> None:
        """Add :data:`LATE_COLUMNS` and mask :data:`LAST_COLUMNS` on unordered rows, in place."""
        add_artist_features(frame, queries, self.affinity, self.artist, self.pop)
        cand = frame[ITEM].to_numpy()
        frame["album_pop_rank"] = self.album_rank[cand]
        codes, uniques = pd.factorize(frame[PLAYLIST_ID].to_numpy())
        rows = pd.Index(queries.ids).get_indexer(uniques)
        scen = np.array([str(s) for s in queries.scenarios])[rows][codes]
        t1, t5, t53, fwd = (np.full(len(frame), np.nan, np.float32) for _ in range(4))
        order = np.argsort(codes, kind="stable")
        bounds = np.r_[0, np.cumsum(np.bincount(codes, minlength=len(uniques)))]
        for g, q in enumerate(rows):
            sel = order[bounds[g] : bounds[g + 1]]
            if scen[sel[0]] in UNORDERED:
                continue
            seeds = queries.tracks(int(q))
            if len(seeds) == 0:
                continue
            c = cand[sel]
            after1, after5, before5 = self._cached_counts(int(seeds[-1]))
            t1[sel], t5[sel] = _lookup(after1, c), _lookup(after5, c)
            back = _lookup(before5, c)
            near = t5[sel] + back
            fwd[sel] = np.where(near > 0, t5[sel] / np.where(near > 0, near, 1.0), np.nan)
            t53[sel] = np.mean([_lookup(self._cached_counts(int(s))[1], c) for s in seeds[-3:]], axis=0)
        frame["trans1_last"], frame["trans5_last"], frame["trans5_last3"], frame["fwd_share"] = (
            t1,
            t5,
            t53,
            fwd,
        )
        unordered = scen == str(Scenario.TITLE_25RAND)
        for column in LAST_COLUMNS:
            if column in frame and unordered.any():
                values = frame[column].to_numpy(np.float32, copy=True)
                values[unordered] = np.nan
                frame[column] = values

    def _counts(self, seed: int) -> tuple[tuple, tuple, tuple]:
        """``(unique, counts)`` of tracks at +1, at +1..+WINDOW and at -WINDOW..-1 around ``seed``."""
        occ = self.occ[self.occ_bounds[seed] : self.occ_bounds[seed + 1]][:TRANSITION_CAP]
        after, before = [], []
        for k in range(1, WINDOW + 1):
            nxt = occ + k
            after.append(self.items[nxt[nxt < self.row_end[occ]]])
            prv = occ - k
            before.append(self.items[prv[prv >= self.row_start[occ]]])
        return _unique(after[0]), _unique(np.concatenate(after)), _unique(np.concatenate(before))


def _unique(values: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    return np.unique(values, return_counts=True)


def _lookup(table: tuple[np.ndarray, np.ndarray], items: np.ndarray) -> np.ndarray:
    keys, counts = table
    if len(keys) == 0:
        return np.zeros(len(items), np.float32)
    pos = np.clip(np.searchsorted(keys, items), 0, len(keys) - 1)
    return np.where(keys[pos] == items, counts[pos], 0).astype(np.float32)
