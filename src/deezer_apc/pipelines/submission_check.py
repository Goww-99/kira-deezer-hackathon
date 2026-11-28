"""``build-split`` and ``check-submission`` commands."""

from __future__ import annotations

from pathlib import Path

from deezer_apc.config import Settings
from deezer_apc.data.loader import load_dataset
from deezer_apc.pipelines.common import FrozenSplit, format_split_table, get_split
from deezer_apc.submission.writer import SubmissionCheck, check_submission


def build_split_command(settings: Settings, rebuild: bool = False) -> tuple[FrozenSplit, str]:
    """Build and freeze the validation split (or show the existing one). Returns ``(split, text)``."""
    frozen = get_split(settings, load_dataset(settings), rebuild=rebuild)
    return frozen, format_split_table(frozen)


def check_submission_file(settings: Settings, path: str | Path) -> SubmissionCheck:
    """Validate a submission CSV against the test input of this profile's dataset."""
    dataset = load_dataset(settings)
    return check_submission(path, dataset.test, dataset.catalog.song_ids)
