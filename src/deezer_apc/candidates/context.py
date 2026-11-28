"""Statistics every generator learns from a set of training playlists.

Fit it on the training playlists **minus the validation playlists** to score validation (no leakage), and on
all training playlists to score the test.
"""

from __future__ import annotations

import time

import numpy as np
import pandas as pd
import scipy.sparse as sp

from deezer_apc.domain.types import Playlists
from deezer_apc.logging_utils import get_logger, memory_mb

log = get_logger(__name__)


class Context:
    """Playlist x track matrix and derived statistics.

    Attributes:
        n_items: catalogue size (length of every per-track array).
        X: (n_playlists, n_items) CSR float32, 1 where the track is in the playlist.
        Xc: same matrix in CSC (fast column slicing: playlists containing a track).
        plen: (n_playlists,) float32 known tracks per playlist.
        pop: (n_items,) float32 number of training playlists containing each track.
        pop_order: (n_items,) track indices sorted by decreasing ``pop`` (ties by index).
        title_list: distinct normalised training titles (row order of ``title_counts``).
        title_index: normalised title -> row of ``title_counts``.
        title_counts: (n_titles, n_items) CSR, how many playlists with that title contain each track.
        title_size: (n_titles,) float32 playlists per title.
    """

    def __init__(self, playlists: Playlists, n_items: int) -> None:
        start = time.perf_counter()
        n = len(playlists)
        data = np.ones(len(playlists.items), np.float32)
        self.X = sp.csr_matrix((data, playlists.items, playlists.offsets), shape=(n, n_items))
        self.Xc = self.X.tocsc()
        self.n_items = n_items
        self.plen = playlists.lengths.astype(np.float32)
        self.pop = np.bincount(playlists.items, minlength=n_items).astype(np.float32)
        self.pop_order = np.argsort(-self.pop, kind="stable")
        self._fit_titles(playlists.titles)
        log.info(
            "context: %s playlists, %s tracks seen, %s distinct titles (%.1fs, RSS %.0f MB)",
            f"{n:,}",
            f"{int((self.pop > 0).sum()):,}",
            f"{len(self.title_index):,}",
            time.perf_counter() - start,
            memory_mb(),
        )

    def _fit_titles(self, titles: np.ndarray) -> None:
        mask = titles != ""
        codes, uniques = pd.factorize(titles[mask])
        self.title_list = [str(t) for t in uniques]
        self.title_index = {t: i for i, t in enumerate(self.title_list)}
        group = sp.csr_matrix(
            (np.ones(len(codes), np.float32), (codes, np.flatnonzero(mask))),
            shape=(len(uniques), len(titles)),
        )
        self.title_counts = (group @ self.X).tocsr()
        self.title_counts.sort_indices()  # sorted indices -> SparseScores without extra sorting
        self.title_size = np.asarray(group.sum(axis=1)).ravel().astype(np.float32)
