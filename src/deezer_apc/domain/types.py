"""Core value types and column-name constants shared by every layer. Pure Python, no I/O.

Candidate frame convention (one row per (playlist, candidate track), rows of one playlist contiguous):

=================  =============================================================
``playlist_id``    string, exactly as in the input files
``item``           int, internal track index (mapped back to ``song_id`` on output)
``s_<generator>``  raw score of each generator
``z_<generator>``  z-score of ``s_<generator>`` inside the playlist
``r_<generator>``  0-based rank of ``s_<generator>`` inside the playlist
``blend``          weighted sum of z-scores
``label``          1 if the track is hidden in the playlist (validation only)
=================  =============================================================
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from deezer_apc.domain.scenarios import Scenario

PLAYLIST_ID = "playlist_id"
ITEM = "item"
LABEL = "label"
BLEND = "blend"
SCENARIO = "scenario"
PART = "part"
TRACK_ID = "track_id"
RANK = "rank"

SUBMISSION_COLUMNS: tuple[str, str, str] = (PLAYLIST_ID, RANK, TRACK_ID)
N_RECOMMENDATIONS = 50

TRAIN_ONLY_COLUMNS: frozenset[str] = frozenset(
    {"nb_tracks", "nb_distinct_artists", "nb_distinct_albums", "nb_favorites"}
)
"""Present in train, absent from test: never use them as features."""


def score_col(generator: str) -> str:
    """Raw-score column of a generator: ``s_<name>``."""
    return f"s_{generator}"


def z_col(generator: str) -> str:
    """Z-score column of a generator: ``z_<name>``."""
    return f"z_{generator}"


def rank_col(generator: str) -> str:
    """Within-playlist rank column of a generator: ``r_<name>``."""
    return f"r_{generator}"


@dataclass(frozen=True)
class Query:
    """What a generator sees for one playlist.

    Attributes:
        qid: position of the playlist in the query table (lets batch-prepared generators look up results).
        seeds: internal track indices of the provided tracks, in playlist order.
        title: normalised title (``""`` if none).
        scenario: detected scenario.
    """

    qid: int
    seeds: tuple[int, ...]
    title: str
    scenario: Scenario

    @property
    def ordered(self) -> bool:
        """False for random-position seeds (``title_25rand``)."""
        return self.scenario is not Scenario.TITLE_25RAND


@dataclass(frozen=True, eq=False)
class Playlists:
    """A table of playlists in compact CSR form (no Python list per playlist).

    Track ``j`` of playlist ``i`` is ``items[offsets[i] + j]``. Tracks are internal catalogue indices in
    playlist order, de-duplicated (first occurrence kept); tracks absent from the metadata are dropped.

    Attributes:
        ids: (n,) object array of ``playlist_id`` strings.
        titles_raw: (n,) object array of raw titles (``None`` if missing).
        titles: (n,) object array of normalised titles (``""`` if missing).
        has_title: (n,) bool, decided on the raw title.
        offsets: (n + 1,) int64 start of each playlist in ``items``.
        items: (total,) int32 catalogue indices.
        n_raw_tracks: (n,) int32 number of tracks in the raw file (before mapping / de-duplication).
        scenarios: (n,) object array of :class:`Scenario` for test input, ``None`` for training data.
    """

    ids: np.ndarray
    titles_raw: np.ndarray
    titles: np.ndarray
    has_title: np.ndarray
    offsets: np.ndarray
    items: np.ndarray
    n_raw_tracks: np.ndarray
    scenarios: np.ndarray | None = None

    def __len__(self) -> int:
        return len(self.ids)

    @property
    def lengths(self) -> np.ndarray:
        """(n,) number of known tracks per playlist."""
        return np.diff(self.offsets)

    def tracks(self, i: int) -> np.ndarray:
        """Known tracks of playlist ``i`` (a view, int32)."""
        return self.items[self.offsets[i] : self.offsets[i + 1]]

    def select(self, mask_or_index: np.ndarray) -> Playlists:
        """Sub-table for a boolean mask or an index array (order of the index array is kept)."""
        index = np.flatnonzero(mask_or_index) if mask_or_index.dtype == bool else np.asarray(mask_or_index)
        lengths = self.lengths[index]
        offsets = np.zeros(len(index) + 1, np.int64)
        np.cumsum(lengths, out=offsets[1:])
        starts = self.offsets[index]
        gather = np.repeat(starts - offsets[:-1], lengths) + np.arange(offsets[-1])
        return Playlists(
            ids=self.ids[index],
            titles_raw=self.titles_raw[index],
            titles=self.titles[index],
            has_title=self.has_title[index],
            offsets=offsets,
            items=self.items[gather],
            n_raw_tracks=self.n_raw_tracks[index],
            scenarios=None if self.scenarios is None else self.scenarios[index],
        )


@dataclass(frozen=True)
class PlaylistSample:
    """One validation playlist cut like a test playlist.

    Attributes:
        playlist_id: original training playlist id (string).
        scenario: assigned scenario.
        title: normalised title if the scenario shows it, else ``""``.
        seeds: provided track indices (in playlist order).
        hidden: tracks to predict (all other tracks of the playlist).
        part: ``"A"`` (tuning / ranker training) or ``"B"`` (measurement).
    """

    playlist_id: str
    scenario: Scenario
    title: str
    seeds: tuple[int, ...]
    hidden: tuple[int, ...]
    part: str
