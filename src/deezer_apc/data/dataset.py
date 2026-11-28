"""The loaded dataset (catalogue, playlists, embeddings) and loading statistics."""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd

from deezer_apc.data.catalog import Catalog
from deezer_apc.data.embeddings import Embeddings
from deezer_apc.domain.types import Playlists


def titles_or_none(titles: pd.Series) -> np.ndarray:
    """Object array of raw titles with every missing value (None / NaN / pd.NA) as ``None``."""
    return titles.astype(object).where(titles.notna(), None).to_numpy()


@dataclass(frozen=True)
class LoadStats:
    """Counts recorded while loading raw files (used by ``validate-data``)."""

    n_metadata_rows: int
    n_metadata_duplicates: int
    n_catalog: int
    n_train_in_files: int
    n_train_selected: int
    n_train_dropped_short: int
    train_track_occurrences: int
    train_track_occurrences_known: int
    n_test_rows: int
    test_track_occurrences: int
    test_track_occurrences_known: int
    n_audio_rows: int
    n_audio_matched: int

    def to_dict(self) -> dict[str, int]:
        """Plain dict (saved as JSON in the cache)."""
        return asdict(self)


@dataclass(frozen=True, eq=False)
class Dataset:
    """Everything loaded from the raw files, with ids mapped to internal indices.

    Attributes:
        catalog: track catalogue (index <-> ``song_id``).
        train: complete training playlists (sorted by ``playlist_id``).
        test: test input playlists with detected scenarios (sorted by ``playlist_id``).
        collab: collaborative embeddings aligned on the catalogue.
        audio: audio embeddings aligned on the catalogue, or ``None`` if not loaded.
        stats: loading statistics.
    """

    catalog: Catalog
    train: Playlists
    test: Playlists
    collab: Embeddings
    audio: Embeddings | None
    stats: LoadStats
