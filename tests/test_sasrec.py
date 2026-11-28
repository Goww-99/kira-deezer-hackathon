"""SASRec (level 4) on tiny data; skipped when PyTorch is not installed."""

import numpy as np
import pytest

pytest.importorskip("torch")

from deezer_apc.config import SequenceSettings  # noqa: E402
from deezer_apc.domain.scenarios import Scenario  # noqa: E402
from deezer_apc.sequence.sasrec import SASRecModel, build_vocabulary, pick_device  # noqa: E402
from tests.factories import make_playlists  # noqa: E402

N = 30
TINY = SequenceSettings(
    device="cpu",
    dim=16,
    layers=1,
    heads=2,
    max_len=10,
    min_count=2,
    batch_size=8,
    epochs=2,
    n_neg=16,
    max_hours=0.1,
)


def _train():
    rng = np.random.default_rng(0)
    lists = []
    for i in range(80):  # two "genres": 0-14 and 15-29, playlists walk through their genre in order
        start = 0 if i % 2 == 0 else 15
        offset = int(rng.integers(0, 5))
        lists.append([start + (offset + j) % 15 for j in range(8)])
    return make_playlists(lists)


def test_device_and_vocabulary() -> None:
    assert pick_device("cpu") == "cpu"
    assert pick_device("auto") in {"cpu", "cuda", "mps"}
    train = make_playlists([[0, 1, 2], [0, 1], [0, 5]])
    vocab = build_vocabulary(train, 10, SequenceSettings(min_count=2))
    assert vocab.tolist() == [0, 1]  # tracks seen at least twice, sorted


def test_future_targets_point_to_later_tracks() -> None:
    model = SASRecModel(np.arange(N), N, TINY, seed=0)
    arr, lengths = model._pad([np.array([1, 2, 3, 4]), np.array([5, 6])])
    targets = model._targets(arr, lengths, np.random.default_rng(0))
    assert targets.shape == (2, 3)
    for t in range(3):  # first sequence: target at position t is one of the later tracks
        assert targets[0, t] in arr[0, t + 1 : lengths[0]]
    assert targets[1, 0] == 6 and (targets[1, 1:] == 0).all()  # padding past the end
    nxt = SASRecModel(np.arange(N), N, SequenceSettings(**{**TINY.__dict__, "target": "next"}), seed=0)
    assert (nxt._targets(arr, lengths, np.random.default_rng(0)) == arr[:, 1:]).all()


def test_fit_score_and_top_tracks() -> None:
    train = _train()
    model = SASRecModel(build_vocabulary(train, N, TINY), N, TINY, seed=0).fit(train)
    queries = make_playlists([[0, 1, 2], [], [99 % N]], scenarios=[Scenario.FIRST5] * 3)
    vectors, ok = model.playlist_vectors(queries, batch_size=2)
    assert vectors.shape == (3, TINY.dim) and ok.tolist() == [True, False, True]
    scores = model.score_pairs(vectors, ok, np.array([0, 0, 1]), np.array([3, 20, 3]), chunk=2)
    assert np.isfinite(scores[:2]).all() and np.isnan(scores[2])  # playlist without seeds -> NaN
    top = model.top_tracks(vectors, ok, queries, k=5, batch=2)
    assert not set(top[0]) & {0, 1, 2}  # seeds excluded
    assert (top[1] == -1).all()


def test_save_load_roundtrip(tmp_path) -> None:
    train = _train()
    model = SASRecModel(build_vocabulary(train, N, TINY), N, TINY, seed=0).fit(train)
    path = tmp_path / "m.pt"
    model.save(path, {"split_id": "x"})
    loaded = SASRecModel.load(path, TINY, N, {"split_id": "x"})
    assert loaded is not None
    q = make_playlists([[0, 1, 2]], scenarios=[Scenario.FIRST5])
    np.testing.assert_allclose(loaded.playlist_vectors(q, 4)[0], model.playlist_vectors(q, 4)[0], atol=1e-6)
    assert SASRecModel.load(path, TINY, N, {"split_id": "other"}) is None
    other = SequenceSettings(**{**TINY.__dict__, "dim": 32})
    assert SASRecModel.load(path, other, N, {"split_id": "x"}) is None
    assert SASRecModel.load(tmp_path / "missing.pt", TINY, N, {}) is None


def test_runtime_settings_do_not_invalidate_a_saved_model(tmp_path) -> None:
    train = _train()
    model = SASRecModel(build_vocabulary(train, N, TINY), N, TINY, seed=0).fit(train)
    model.save(tmp_path / "m.pt", {"split_id": "x"})
    runtime = SequenceSettings(
        **{**TINY.__dict__, "infer_batch": 7, "score_chunk_rows": 11, "refit_full": True}
    )
    assert SASRecModel.load(tmp_path / "m.pt", runtime, N, {"split_id": "x"}) is not None
