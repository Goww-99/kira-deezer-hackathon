"""Expected raw-file layout and columns; validation of every parquet shard before loading.

Only parquet footers are read (no data), so validation is instant even on the full dataset.
All problems are collected and reported together in one :class:`SchemaError`.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

TypeCheck = Callable[[pa.DataType], bool]


def _is_string(t: pa.DataType) -> bool:
    return pa.types.is_string(t) or pa.types.is_large_string(t)


def _is_list_of(check: TypeCheck) -> TypeCheck:
    def inner(t: pa.DataType) -> bool:
        return (pa.types.is_list(t) or pa.types.is_large_list(t)) and check(t.value_type)

    return inner


KINDS: dict[str, TypeCheck] = {
    "string": _is_string,
    "int": pa.types.is_integer,
    "float": pa.types.is_floating,
    "list<string>": _is_list_of(_is_string),
    "list<int>": _is_list_of(pa.types.is_integer),
}


@dataclass(frozen=True)
class ColumnSpec:
    """One expected column: name, kind (key of :data:`KINDS`) and whether it must be present."""

    name: str
    kind: str
    required: bool = True


@dataclass(frozen=True)
class DatasetSpec:
    """One raw dataset: folder (relative to ``raw_dir``), file glob and columns."""

    key: str
    folder: str
    columns: tuple[ColumnSpec, ...]
    required: bool = True
    pattern: str = "*.parquet"


TRAIN = DatasetSpec(
    "train",
    "playlists/train",
    (
        ColumnSpec("playlist_id", "string"),
        ColumnSpec("title", "string"),
        ColumnSpec("tracks", "list<string>"),
        ColumnSpec("nb_tracks", "int", required=False),
        ColumnSpec("nb_distinct_artists", "int", required=False),
        ColumnSpec("nb_distinct_albums", "int", required=False),
        ColumnSpec("nb_favorites", "int", required=False),
    ),
)
TEST = DatasetSpec(
    "test",
    "playlists/test-input",
    (
        ColumnSpec("playlist_id", "string"),
        ColumnSpec("title", "string"),
        ColumnSpec("tracks", "list<string>"),
    ),
)
METADATA = DatasetSpec(
    "metadata",
    "tracks",
    (
        ColumnSpec("song_id", "string"),
        ColumnSpec("album_id", "string"),
        ColumnSpec("artist_id", "string"),
        ColumnSpec("popularity_rank", "int"),
        ColumnSpec("collaborative_embedding", "list<int>"),
        ColumnSpec("collaborative_embedding_scale", "float"),
        ColumnSpec("lyrics_id", "string", required=False),
        ColumnSpec("song_title", "string", required=False),
        ColumnSpec("album_title", "string", required=False),
        ColumnSpec("artist_name", "string", required=False),
        ColumnSpec("lyrics_extract", "string", required=False),
    ),
)
AUDIO = DatasetSpec(
    "audio",
    "embeddings-audio",
    (
        ColumnSpec("song_id", "string"),
        ColumnSpec("audio_embedding", "list<int>"),
        ColumnSpec("audio_embedding_scale", "float"),
    ),
    required=False,
)
ALL_DATASETS: tuple[DatasetSpec, ...] = (TRAIN, TEST, METADATA, AUDIO)


class SchemaError(ValueError):
    """Raised when raw files are missing or have unexpected columns / types."""


@dataclass
class SchemaReport:
    """Result of :func:`validate_raw_files`: files found per dataset and non-fatal warnings."""

    files: dict[str, list[Path]] = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)


def dataset_files(raw_dir: str | Path, spec: DatasetSpec) -> list[Path]:
    """All shards of a dataset, sorted (read them together)."""
    return sorted((Path(raw_dir) / spec.folder).glob(spec.pattern))


def validate_raw_files(raw_dir: str | Path, use_audio: bool = True) -> SchemaReport:
    """Check that every required dataset exists and every shard has the expected columns and types.

    Args:
        raw_dir: folder passed to ``download-datasets.py --output``.
        use_audio: also validate audio embeddings if present.

    Returns:
        A :class:`SchemaReport` listing the files of each dataset.

    Raises:
        SchemaError: listing every problem found.
    """
    raw_dir = Path(raw_dir)
    report, errors = SchemaReport(), []
    for spec in ALL_DATASETS:
        if spec is AUDIO and not use_audio:
            continue
        files = dataset_files(raw_dir, spec)
        if not files:
            message = f"{spec.key}: no files matching {raw_dir / spec.folder / spec.pattern}"
            (errors if spec.required else report.warnings).append(message)
            continue
        report.files[spec.key] = files
        for path in files:
            errors += _check_file(path, spec, report.warnings)
    if errors:
        hint = "Expected the layout produced by `download-datasets.py --output <raw_dir>` (HANDOVER §2)."
        raise SchemaError("raw data check failed:\n  - " + "\n  - ".join(errors) + f"\n{hint}")
    return report


def _check_file(path: Path, spec: DatasetSpec, warnings: list[str]) -> list[str]:
    try:
        schema = pq.read_schema(path)
    except Exception as exc:  # corrupt / partial download
        return [f"{path}: cannot read parquet footer ({type(exc).__name__}: {exc})"]
    errors = []
    for col in spec.columns:
        if col.name not in schema.names:
            if col.required:
                errors.append(f"{path.name}: missing column '{col.name}' (expected {col.kind})")
            continue
        actual = schema.field(col.name).type
        if not KINDS[col.kind](actual):
            errors.append(f"{path.name}: column '{col.name}' has type {actual}, expected {col.kind}")
    known = {c.name for c in spec.columns}
    extra = [n for n in schema.names if n not in known]
    if extra:
        warnings.append(f"{path.name}: unexpected extra columns {extra} (ignored)")
    return errors
