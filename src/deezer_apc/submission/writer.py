"""Fill predictions to 50 valid tracks, write the submission CSV and validate it.

CSV: UTF-8, header ``playlist_id,rank,track_id``, 50 rows per playlist, ranks 1..50,
``track_id`` = ``song_id``.
Checks (HANDOVER §5.6): header; 50 distinct tracks with ranks 1..50 per playlist; no provided track; every
``track_id`` in the metadata; every evaluated test playlist present; no unknown playlist. Control playlists
(scenario ``other``) are optional: we predict them, and a file without them is still valid.
"""

from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from deezer_apc.domain.scenarios import Scenario
from deezer_apc.domain.types import (
    N_RECOMMENDATIONS,
    PLAYLIST_ID,
    RANK,
    SUBMISSION_COLUMNS,
    TRACK_ID,
    Playlists,
)
from deezer_apc.logging_utils import get_logger

log = get_logger(__name__)


class SubmissionError(ValueError):
    """Raised when a submission breaks a rule; the message lists the problems."""


@dataclass(frozen=True)
class SubmissionCheck:
    """Summary of a valid submission."""

    path: Path
    rows: int
    playlists: int
    evaluated_playlists: int
    control_playlists: int


def fill_predictions(top: np.ndarray, queries: Playlists, fallback: np.ndarray) -> np.ndarray:
    """Guarantee 50 distinct, non-seed tracks per playlist.

    Args:
        top: (n, k) ranked items, ``-1`` = empty.
        queries: the playlists (seeds = items), aligned with ``top``.
        fallback: track indices in fill order (most popular first); must hold >= 50 + max seeds tracks.

    Returns:
        (n, 50) int64: valid model predictions first (order kept), then fallback tracks.
    """
    out = np.empty((len(queries), N_RECOMMENDATIONS), np.int64)
    max_seeds = int(queries.lengths.max(initial=0))
    head = fallback[: N_RECOMMENDATIONS + max_seeds + top.shape[1]]
    for i in range(len(queries)):
        seeds = queries.tracks(i)
        row = top[i][top[i] >= 0]
        row = row[~np.isin(row, seeds)]
        row = row[np.sort(np.unique(row, return_index=True)[1])][:N_RECOMMENDATIONS]
        if len(row) < N_RECOMMENDATIONS:
            extra = head[~np.isin(head, np.concatenate([row, seeds]))][: N_RECOMMENDATIONS - len(row)]
            row = np.concatenate([row, extra])
        if len(row) < N_RECOMMENDATIONS:
            raise ValueError("fallback list too short to fill 50 tracks")
        out[i] = row
    return out


def write_submission(
    path: str | Path,
    queries: Playlists,
    predictions: np.ndarray,
    song_ids: np.ndarray,
    include_controls: bool = False,
) -> SubmissionCheck:
    """Write the CSV and validate the written file.

    Args:
        path: output CSV path (parent folders are created).
        queries: test input playlists (ids, seeds, scenarios).
        predictions: (n, 50) item indices aligned with ``queries`` (see :func:`fill_predictions`).
        song_ids: catalogue ``song_id`` per item index.
        include_controls: also write the (optional, unscored) control playlists. False gives exactly
            50 rows x 7,000 evaluated playlists = 350,000 rows, as rules.md specifies.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if predictions.shape != (len(queries), N_RECOMMENDATIONS):
        raise SubmissionError(f"predictions have shape {predictions.shape}, expected ({len(queries)}, 50)")
    keep = np.array([include_controls or s is not Scenario.OTHER for s in queries.scenarios], bool)
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(SUBMISSION_COLUMNS)
        for pid, row in zip(queries.ids[keep], predictions[keep], strict=True):
            for rank, item in enumerate(row, start=1):
                writer.writerow((pid, rank, song_ids[item]))
    return check_submission(path, queries, song_ids)


def check_submission(path: str | Path, test: Playlists, song_ids: np.ndarray) -> SubmissionCheck:
    """Validate a submission file against the test input; raises :class:`SubmissionError` listing problems."""
    path = Path(path)
    sub = pd.read_csv(path, dtype=str, keep_default_na=False, encoding="utf-8")
    problems: list[str] = []
    if list(sub.columns) != list(SUBMISSION_COLUMNS):
        raise SubmissionError(f"header is {list(sub.columns)}, expected {list(SUBMISSION_COLUMNS)}")
    per = sub.groupby(PLAYLIST_ID, sort=False)
    sizes = per.size()
    if not sizes.eq(N_RECOMMENDATIONS).all():
        problems.append(f"{int((sizes != N_RECOMMENDATIONS).sum())} playlists do not have exactly 50 rows")
    if not per[TRACK_ID].nunique().eq(sizes).all():
        problems.append("duplicate tracks inside a playlist")
    ranks = pd.to_numeric(sub[RANK], errors="coerce")
    expected_ranks = per.cumcount() + 1
    if ranks.isna().any() or not (ranks.to_numpy() == expected_ranks.to_numpy()).all():
        problems.append("ranks must be 1..50 in order within each playlist")
    unknown_tracks = ~sub[TRACK_ID].isin(set(song_ids))
    if unknown_tracks.any():
        problems.append(f"{int(unknown_tracks.sum())} track_id not in the metadata")
    problems += _check_playlists(sub, test, song_ids)
    if problems:
        raise SubmissionError(f"{path}: " + "; ".join(problems))
    evaluated = {pid for pid, s in zip(test.ids, test.scenarios, strict=True) if s is not Scenario.OTHER}
    present = set(sizes.index)
    result = SubmissionCheck(path, len(sub), len(present), len(present & evaluated), len(present - evaluated))
    log.info(
        "submission OK %s | %s rows | %s playlists (%s evaluated + %s control)",
        path,
        f"{result.rows:,}",
        f"{result.playlists:,}",
        f"{result.evaluated_playlists:,}",
        f"{result.control_playlists:,}",
    )
    return result


def _check_playlists(sub: pd.DataFrame, test: Playlists, song_ids: np.ndarray) -> list[str]:
    problems = []
    all_ids = set(test.ids)
    evaluated = {pid for pid, s in zip(test.ids, test.scenarios, strict=True) if s is not Scenario.OTHER}
    present = set(sub[PLAYLIST_ID])
    if missing := evaluated - present:
        problems.append(f"{len(missing)} evaluated test playlists missing (e.g. {sorted(missing)[:3]})")
    if extra := present - all_ids:
        problems.append(f"{len(extra)} playlist_id not in the test input (e.g. {sorted(extra)[:3]})")
    seeds = pd.DataFrame(
        {PLAYLIST_ID: np.repeat(test.ids, test.lengths), TRACK_ID: song_ids[test.items]}
    ).drop_duplicates()
    clash = sub.merge(seeds, on=[PLAYLIST_ID, TRACK_ID], how="inner")
    if len(clash):
        problems.append(f"{len(clash)} predictions repeat a provided track")
    return problems
