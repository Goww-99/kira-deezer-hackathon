import numpy as np
import pyarrow.parquet as pq
import pytest

from deezer_apc.config import load_settings
from deezer_apc.data.loader import load_dataset, read_raw_dataset
from deezer_apc.domain.scenarios import Scenario
from tests.synthetic import N_TRACKS, N_TRAIN, UNKNOWN_TRACK_ID


@pytest.fixture()
def dataset(synthetic_config):
    return read_raw_dataset(load_settings(synthetic_config))


def _raw_rows(synthetic_data, folder: str) -> dict[str, dict]:
    files = sorted((synthetic_data.raw_dir / "playlists" / folder).glob("*.parquet"))
    return {r["playlist_id"]: r for f in files for r in pq.read_table(f).to_pylist()}


def test_catalog_is_sorted_strings(dataset, synthetic_data) -> None:
    ids = dataset.catalog.song_ids
    assert len(ids) == N_TRACKS
    assert ids.dtype == object and all(isinstance(s, str) for s in ids)
    assert list(ids) == sorted(synthetic_data.song_ids)


def test_train_tracks_map_back_in_order(dataset, synthetic_data) -> None:
    raw = _raw_rows(synthetic_data, "train")
    train = dataset.train
    assert len(train) == N_TRAIN
    assert list(train.ids) == sorted(raw)  # both shards read, sorted by playlist_id
    for i in (0, 7, len(train) - 1):
        assert list(dataset.catalog.song_ids[train.tracks(i)]) == raw[train.ids[i]]["tracks"]


def test_test_scenarios_use_raw_counts(dataset, synthetic_data) -> None:
    test = dataset.test
    detected = dict(zip(test.ids, (str(s) for s in test.scenarios), strict=True))
    assert detected == synthetic_data.test_scenarios
    i = next(k for k in range(len(test)) if test.n_raw_tracks[k] == 3)
    assert test.scenarios[i] is Scenario.OTHER
    assert test.lengths[i] == 2  # unknown track dropped from seeds, but counted for the scenario
    assert UNKNOWN_TRACK_ID not in set(dataset.catalog.song_ids[test.items])
    assert dataset.stats.test_track_occurrences == dataset.stats.test_track_occurrences_known + 1


def test_titles_raw_and_normalised(dataset) -> None:
    test = dataset.test
    for raw, norm, flag in zip(test.titles_raw, test.titles, test.has_title, strict=True):
        assert flag == (raw is not None)
        assert (norm != "") == flag
    assert "музыка" in set(dataset.train.titles)


def test_embeddings_and_popularity_aligned(dataset) -> None:
    assert dataset.collab.codes.shape == (N_TRACKS, 16)
    assert dataset.collab.has[1] == False  # noqa: E712 - the all-zero vector (row order = sorted ids)
    assert dataset.audio is not None and dataset.audio.has.mean() < 1.0
    assert dataset.catalog.is_unranked.any()


def test_train_sample_is_deterministic_exact_and_inside_sql(synthetic_config) -> None:
    s = load_settings(synthetic_config, ["data.train_sample=100"])
    a, b = read_raw_dataset(s), read_raw_dataset(s)
    assert len(a.train) == 100 and a.stats.n_train_in_files == N_TRAIN
    np.testing.assert_array_equal(a.train.ids, b.train.ids)
    other_seed = read_raw_dataset(load_settings(synthetic_config, ["data.train_sample=100", "seed=7"]))
    assert set(other_seed.train.ids) != set(a.train.ids)


def test_restrict_catalog_keeps_only_used_tracks(synthetic_config) -> None:
    s = load_settings(synthetic_config, ["data.train_sample=20", "data.restrict_catalog=true"])
    d = read_raw_dataset(s)
    assert d.catalog.n_items < N_TRACKS
    used = np.zeros(d.catalog.n_items, bool)
    used[d.train.items] = True
    used[d.test.items] = True
    assert used.all()
    assert len(d.collab.has) == d.catalog.n_items


def test_min_playlist_tracks_filter(synthetic_config) -> None:
    d = read_raw_dataset(load_settings(synthetic_config, ["data.min_playlist_tracks=20"]))
    assert d.train.lengths.min() >= 20
    assert d.stats.n_train_dropped_short == N_TRAIN - len(d.train)


def test_cache_roundtrip_and_invalidation(synthetic_config) -> None:
    s = load_settings(synthetic_config)
    first = load_dataset(s)
    manifest = s.cache_dir / "dataset" / "manifest.json"
    assert manifest.exists()
    second = load_dataset(s)
    for name in ("ids", "titles", "offsets", "items", "n_raw_tracks", "has_title"):
        np.testing.assert_array_equal(getattr(second.test, name), getattr(first.test, name))
    assert list(second.test.scenarios) == list(first.test.scenarios)
    np.testing.assert_array_equal(second.collab.vectors(), first.collab.vectors())
    assert second.stats == first.stats
    changed = load_dataset(load_settings(synthetic_config, ["data.train_sample=50"]))
    assert len(changed.train) == 50  # settings changed -> cache rebuilt, not reused


def test_control_file_rows_are_other(synthetic_data, synthetic_config, tmp_path) -> None:
    import shutil

    import pyarrow as pa

    from tests.synthetic import TEST_SCHEMA

    raw = tmp_path / "raw_with_controls"
    shutil.copytree(synthetic_data.raw_dir, raw)
    controls = [
        {"playlist_id": f"ctl{i}", "title": "looks normal", "tracks": synthetic_data.song_ids[:10]}
        for i in range(4)
    ]
    pq.write_table(
        pa.Table.from_pylist(controls, schema=TEST_SCHEMA),
        raw / "playlists" / "test-input" / "playlists_test_input-controls-v1.parquet",
    )
    d = read_raw_dataset(load_settings(synthetic_config, [f"data.raw_dir={raw.as_posix()}"]))
    scen = dict(zip(d.test.ids, d.test.scenarios, strict=True))
    assert all(scen[f"ctl{i}"] is Scenario.OTHER for i in range(4))  # would be title_10 by clues alone
    assert sum(s is Scenario.TITLE_10 for s in scen.values()) == 6


def test_sql_codes_match_python_factorize(dataset, synthetic_data) -> None:
    import pandas as pd

    from deezer_apc.data.catalog import build_catalog

    meta = pq.read_table(next((synthetic_data.raw_dir / "tracks").glob("*.parquet"))).to_pandas()
    expected = build_catalog(meta.sort_values("song_id").reset_index(drop=True))
    np.testing.assert_array_equal(dataset.catalog.artist, expected.artist)
    np.testing.assert_array_equal(dataset.catalog.album, expected.album)
    np.testing.assert_array_equal(dataset.catalog.popularity_rank, expected.popularity_rank)
    assert isinstance(pd.Series(dataset.catalog.song_ids).iloc[0], str)


def test_audio_projection_streamed_in_batches(synthetic_config) -> None:
    full = read_raw_dataset(load_settings(synthetic_config, ["data.audio_dim=null"]))
    proj = read_raw_dataset(
        load_settings(
            synthetic_config, ["data.audio_dim=4", "data.audio_batch_rows=100", "data.audio_fit_rows=300"]
        )
    )
    assert full.audio.dim == 8 and proj.audio.dim == 4
    assert proj.audio.codes.dtype == np.int8
    np.testing.assert_array_equal(proj.audio.has, full.audio.has)
    np.testing.assert_allclose(proj.audio.scale, full.audio.scale)  # original magnitude kept
    rows = np.flatnonzero(full.audio.has)[:200]
    cos_full = full.audio.vectors(rows) @ full.audio.vectors(rows).T
    cos_proj = proj.audio.vectors(rows) @ proj.audio.vectors(rows).T
    assert np.corrcoef(cos_full.ravel(), cos_proj.ravel())[0, 1] > 0.8  # similarities mostly preserved


def test_audio_center_projection_and_fingerprint(synthetic_config) -> None:
    from deezer_apc.data.loader import dataset_fingerprint

    over = ["data.audio_dim=4", "data.audio_batch_rows=100", "data.audio_fit_rows=300"]
    plain = load_settings(synthetic_config, over)
    centred = load_settings(synthetic_config, [*over, "data.audio_center=true"])
    assert "audio_center" not in dataset_fingerprint(plain)  # off: existing caches stay valid
    assert dataset_fingerprint(centred)["audio_center"] is True
    proj = read_raw_dataset(centred)
    assert proj.audio.dim == 4 and proj.audio.codes.dtype == np.int8
    np.testing.assert_allclose(proj.audio.scale, read_raw_dataset(plain).audio.scale)
