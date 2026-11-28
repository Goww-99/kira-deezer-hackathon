import shutil

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from deezer_apc.data.schema import SchemaError, validate_raw_files


def test_synthetic_data_passes(synthetic_data) -> None:
    report = validate_raw_files(synthetic_data.raw_dir)
    assert len(report.files["train"]) == 2
    assert set(report.files) == {"train", "test", "metadata", "audio"}


def _copy(synthetic_data, tmp_path):
    raw = tmp_path / "raw"
    shutil.copytree(synthetic_data.raw_dir, raw)
    return raw


def test_missing_dataset_folder(synthetic_data, tmp_path) -> None:
    raw = _copy(synthetic_data, tmp_path)
    shutil.rmtree(raw / "tracks")
    with pytest.raises(SchemaError, match="metadata: no files"):
        validate_raw_files(raw)


def test_missing_audio_is_only_a_warning(synthetic_data, tmp_path) -> None:
    raw = _copy(synthetic_data, tmp_path)
    shutil.rmtree(raw / "embeddings-audio")
    report = validate_raw_files(raw)
    assert any("audio" in w for w in report.warnings)


def test_missing_column_and_wrong_type_are_both_reported(synthetic_data, tmp_path) -> None:
    raw = _copy(synthetic_data, tmp_path)
    path = next((raw / "playlists" / "test-input").glob("*.parquet"))
    table = pq.read_table(path).drop(["title"])
    table = table.set_column(0, "playlist_id", pa.array(range(table.num_rows), pa.int64()))
    pq.write_table(table, path)
    with pytest.raises(SchemaError) as err:
        validate_raw_files(raw)
    message = str(err.value)
    assert "missing column 'title'" in message
    assert "'playlist_id' has type int64, expected string" in message


def test_corrupt_shard(synthetic_data, tmp_path) -> None:
    raw = _copy(synthetic_data, tmp_path)
    (raw / "playlists" / "train" / "playlists_train-000000000009.parquet").write_bytes(b"not parquet")
    with pytest.raises(SchemaError, match="cannot read parquet footer"):
        validate_raw_files(raw)
