"""``validate-data``: check the raw files, load the dataset (builds the cache) and summarise it."""

from __future__ import annotations

from typing import Any

from deezer_apc.config import Settings
from deezer_apc.data import cache
from deezer_apc.data.loader import load_dataset
from deezer_apc.data.report import format_summary, summarise
from deezer_apc.data.schema import validate_raw_files
from deezer_apc.logging_utils import get_logger, timed

log = get_logger(__name__)
SUMMARY_FILE = "data_summary.json"


def validate_data(settings: Settings, use_cache: bool = True) -> tuple[dict[str, Any], str]:
    """Validate raw files, load them and return ``(summary dict, printable text)``.

    Also writes the summary to ``<cache_dir>/<profile>/data_summary.json``.

    Raises:
        deezer_apc.data.schema.SchemaError: if raw files are missing or malformed.
    """
    with timed(log, "schema check"):
        schema = validate_raw_files(settings.data.raw_dir, settings.data.use_audio)
    for warning in schema.warnings:
        log.warning("%s", warning)
    with timed(log, f"load dataset (profile {settings.profile})"):
        dataset = load_dataset(settings, use_cache=use_cache)
    summary = summarise(dataset, schema.warnings)
    summary["files"] = {key: len(paths) for key, paths in schema.files.items()}
    cache.save_json(summary, settings.cache_dir / SUMMARY_FILE)
    return summary, format_summary(summary)
