"""The synthetic fixture must have the exact real schema, or every later test is meaningless."""

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from deezer_apc.domain.scenarios import scenario_of
from deezer_apc.domain.text import has_title
from deezer_apc.domain.types import TRAIN_ONLY_COLUMNS
from tests.synthetic import AUDIO_SCHEMA, META_SCHEMA, TEST_SCHEMA, TRAIN_SCHEMA, UNKNOWN_TRACK_ID


def _read(raw, pattern: str) -> pa.Table:
    files = sorted(raw.glob(pattern))
    assert files, pattern
    return pa.concat_tables(pq.read_table(f) for f in files)


def test_layout_and_schemas(synthetic_data) -> None:
    raw = synthetic_data.raw_dir
    assert len(list(raw.glob("playlists/train/playlists_train-*.parquet"))) == 2
    assert _read(raw, "playlists/train/*.parquet").schema.equals(TRAIN_SCHEMA)
    assert _read(raw, "playlists/test-input/*.parquet").schema.equals(TEST_SCHEMA)
    assert _read(raw, "tracks/*.parquet").schema.equals(META_SCHEMA)
    assert _read(raw, "embeddings-audio/*.parquet").schema.equals(AUDIO_SCHEMA)


def test_train_only_columns_absent_from_test(synthetic_data) -> None:
    test_cols = set(_read(synthetic_data.raw_dir, "playlists/test-input/*.parquet").column_names)
    train_cols = set(_read(synthetic_data.raw_dir, "playlists/train/*.parquet").column_names)
    assert train_cols >= TRAIN_ONLY_COLUMNS
    assert not TRAIN_ONLY_COLUMNS & test_cols


def test_test_file_covers_all_scenarios(synthetic_data) -> None:
    test = _read(synthetic_data.raw_dir, "playlists/test-input/*.parquet").to_pylist()
    detected = {r["playlist_id"]: scenario_of(has_title(r["title"]), len(r["tracks"] or [])) for r in test}
    assert detected == synthetic_data.test_scenarios
    assert set(detected.values()) == {
        "title_only",
        "title_1",
        "first5",
        "first10",
        "title_10",
        "title_25rand",
        "other",
    }
    all_test_tracks = {t for r in test for t in r["tracks"] or []}
    assert UNKNOWN_TRACK_ID in all_test_tracks
    assert UNKNOWN_TRACK_ID not in set(synthetic_data.song_ids)


def test_metadata_edge_cases(synthetic_data) -> None:
    meta = _read(synthetic_data.raw_dir, "tracks/*.parquet").to_pandas()
    assert meta["song_id"].map(type).eq(str).all()
    assert meta["song_id"].str.isdigit().all()  # numeric-looking: must never be cast to int
    pop = meta["popularity_rank"]
    assert (pop == 0).any() and pop.max() == 1_000_000 and pop[pop > 0].min() >= 1
    assert meta["collaborative_embedding"].isna().any()
    zero = meta.iloc[1]
    assert not np.any(zero["collaborative_embedding"]) and zero["collaborative_embedding_scale"] == 0


def test_quantisation_roundtrip(synthetic_data) -> None:
    meta = (
        _read(synthetic_data.raw_dir, "tracks/*.parquet")
        .to_pandas()
        .dropna(subset=["collaborative_embedding"])
    )
    codes = np.stack(meta["collaborative_embedding"].to_numpy())
    assert codes.dtype == np.int8 and np.abs(codes).max() == 127
    scale = meta["collaborative_embedding_scale"].to_numpy()
    nonzero = scale > 0
    assert (np.abs(codes[nonzero]).max(axis=1) == 127).all()  # max |x| maps to code 127
