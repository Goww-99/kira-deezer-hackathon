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
