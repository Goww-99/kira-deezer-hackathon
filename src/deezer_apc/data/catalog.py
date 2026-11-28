"""The track catalogue: ``song_id`` <-> internal index, artist / album codes and popularity.

Index ``i`` is the position of the track in the catalogue sorted by ``song_id`` (deterministic regardless of
shard order). ``popularity_rank`` follows the official definition: **1 = least popular ... 1,000,000 = most
popular, 0 = unranked**. Unranked tracks are treated as least popular (score 0) and flagged.

Artefact ``catalog.parquet`` (see :mod:`deezer_apc.data.cache`): ``song_id`` string, ``artist`` int32,
``album`` int32, ``popularity_rank`` int32, one row per index in order.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

MAX_POPULARITY_RANK = 1_000_000
"""Most popular track's ``popularity_rank`` (official data description)."""
UNRANKED = 0
MISSING_CODE = -1
"""Artist / album code used when the id is missing."""


@dataclass(frozen=True, eq=False)
class Catalog:
    """Per-track arrays aligned on the internal index.

    Attributes:
        song_ids: (n,) object array of ``song_id`` strings, sorted.
        artist: (n,) int32 artist code from ``artist_id`` (``MISSING_CODE`` if missing).
        album: (n,) int32 album code from ``album_id`` (``MISSING_CODE`` if missing).
        popularity_rank: (n,) int32 raw rank (0 = unranked).
    """

    song_ids: np.ndarray
    artist: np.ndarray
    album: np.ndarray
    popularity_rank: np.ndarray

    @property
    def n_items(self) -> int:
        """Number of tracks in the catalogue."""
        return len(self.song_ids)

    @property
    def is_unranked(self) -> np.ndarray:
        """(n,) bool, True where ``popularity_rank == 0``."""
        return self.popularity_rank == UNRANKED

    @property
    def popularity_score(self) -> np.ndarray:
        """(n,) float32 in [0, 1]: higher = more popular, unranked = 0."""
        return popularity_score(self.popularity_rank)

    def to_frame(self) -> pd.DataFrame:
        """Columns ``song_id, artist, album, popularity_rank`` in index order."""
        return pd.DataFrame(
            {
                "song_id": self.song_ids,
                "artist": self.artist,
                "album": self.album,
                "popularity_rank": self.popularity_rank,
            }
        )

    @classmethod
    def from_frame(cls, frame: pd.DataFrame) -> Catalog:
        """Inverse of :meth:`to_frame`."""
        return cls(
            song_ids=frame["song_id"].astype(object).to_numpy(),
            artist=frame["artist"].to_numpy(np.int32),
            album=frame["album"].to_numpy(np.int32),
            popularity_rank=frame["popularity_rank"].to_numpy(np.int32),
        )


def popularity_score(rank: np.ndarray) -> np.ndarray:
    """Map raw ``popularity_rank`` to a [0, 1] score where higher = more popular and unranked (0) = 0."""
    rank = np.asarray(rank)
    if rank.size and (rank.min() < 0 or rank.max() > MAX_POPULARITY_RANK):
        raise ValueError(f"popularity_rank outside [0, {MAX_POPULARITY_RANK}]")
    return (rank.astype(np.float32) / np.float32(MAX_POPULARITY_RANK)).astype(np.float32)


def build_catalog(frame: pd.DataFrame) -> Catalog:
    """Build a :class:`Catalog` from metadata rows already sorted by ``song_id`` with unique ids.

    Args:
        frame: columns ``song_id``, ``artist_id``, ``album_id``, ``popularity_rank``.

    Returns:
        The catalogue; artist / album codes come from the **ids** (never from names).
    """
    return catalog_from_columns(
        frame["song_id"].astype(object).to_numpy(),
        _codes(frame["artist_id"]),
        _codes(frame["album_id"]),
        frame["popularity_rank"].fillna(UNRANKED).to_numpy(np.int64),
    )


def catalog_from_columns(
    song_ids: np.ndarray, artist: np.ndarray, album: np.ndarray, popularity_rank: np.ndarray
) -> Catalog:
    """Build a :class:`Catalog` from aligned arrays (ids sorted and unique; codes ``-1`` = missing)."""
    if len(song_ids) > 1 and not (song_ids[1:] > song_ids[:-1]).all():
        raise ValueError("metadata rows must be sorted by song_id with unique ids")
    rank = np.clip(np.asarray(popularity_rank, np.int64), UNRANKED, MAX_POPULARITY_RANK)
    return Catalog(
        song_ids=np.asarray(song_ids, dtype=object),
        artist=np.asarray(artist, np.int32),
        album=np.asarray(album, np.int32),
        popularity_rank=rank.astype(np.int32),
    )


def _codes(ids: pd.Series) -> np.ndarray:
    codes, _ = pd.factorize(ids, sort=True)  # NaN / None -> -1 == MISSING_CODE
    return codes.astype(np.int32)
