import numpy as np
import pandas as pd
import pytest

from deezer_apc.candidates.base import SparseScores
from deezer_apc.candidates.blend import add_zscores, apply_blend, top_items
from deezer_apc.candidates.builder import build_candidates, candidate_recall, top_k
from deezer_apc.candidates.context import Context
from deezer_apc.candidates.registry import make_generators
from deezer_apc.config import CandidateSettings
from deezer_apc.domain.scenarios import Scenario
from tests.factories import make_playlists, make_split

N_ITEMS = 12


@pytest.fixture()
def setup():
    train = make_playlists(
        [[0, 1, 2, 3], [0, 1, 4], [5, 6, 7], [5, 6, 8], [9, 10]], titles=["a", "a", "b", "b", "c"]
    )
    ctx = Context(train, N_ITEMS)
    split = make_split(
        seeds=[[0], [5, 6], []],
        hidden=[[1, 2], [7, 8], [9, 10]],
        scenarios=[Scenario.TITLE_1, Scenario.FIRST5, Scenario.TITLE_ONLY],
    )
    queries = split.queries
    titles = np.array(["a", "", "c"], dtype=object)  # first5 has no title
    queries = type(queries)(**{**queries.__dict__, "titles": titles})
    split = type(split)(queries, split.hidden_offsets, split.hidden_items, split.parts)
    settings = CandidateSettings(n_cand=5, n_pop_cand=3)
    gens = make_generators(["pop", "title", "cooc"], ctx, settings)
    return split, gens, settings


def test_pool_structure_and_labels(setup) -> None:
    split, gens, settings = setup
    pool = build_candidates(gens, split.queries, settings, (split.hidden_offsets, split.hidden_items), 0)
    f = pool.frame
    assert list(f.columns) == ["playlist_id", "scenario", "item", "s_pop", "s_title", "s_cooc", "label"]
    assert list(pd.unique(f["playlist_id"])) == ["p0", "p1", "p2"]  # contiguous, query order
    for i, pid in enumerate(["p0", "p1", "p2"]):
        rows = f[f.playlist_id == pid]
        assert not set(rows["item"]) & set(split.queries.tracks(i).tolist())  # seeds never candidates
        assert set(rows.loc[rows.label == 1, "item"]) == set(rows["item"]) & set(split.hidden(i).tolist())
    assert (f.loc[f.playlist_id == "p1", "s_title"] == 0).all()  # no title -> generator silent
    assert (f.loc[f.playlist_id == "p2", "s_cooc"] == 0).all()  # no seeds -> generator silent
    recall = candidate_recall(pool, split.queries, split.n_hidden)
    assert recall.loc["first5", "POOL"] == 1.0
    assert recall.loc["title_only", "title"] == 1.0


def test_top_k_excludes_and_filters() -> None:
    scores = np.array([5.0, 0.0, 3.0, 9.0, -1.0], np.float32)
    assert top_k(scores, 2, np.array([3]), positive_only=True).tolist() == [0, 2]
    assert top_k(scores, 10, np.array([], np.int64), positive_only=True).tolist() == [3, 0, 2]
    assert len(top_k(scores, 10, np.array([], np.int64), positive_only=False)) == 5


def test_sparse_and_dense_top_k_agree() -> None:
    rng = np.random.default_rng(0)
    dense = np.where(rng.random(1000) < 0.05, rng.random(1000), 0).astype(np.float32)
    nz = np.flatnonzero(dense)
    sparse = SparseScores(nz.astype(np.int64), dense[nz])
    exclude = nz[:3]
    np.testing.assert_array_equal(top_k(dense, 20, exclude, True), top_k(sparse, 20, exclude, True))
    np.testing.assert_allclose(sparse.gather(np.arange(1000)), dense)


def test_zscores_and_blend(setup) -> None:
    split, gens, settings = setup
    f = build_candidates(gens, split.queries, settings, None, 0).frame
    add_zscores(f, ["pop", "title", "cooc"])
    means = f.groupby("playlist_id")["z_pop"].mean()
    np.testing.assert_allclose(means.to_numpy(), 0, atol=1e-5)
    assert (f.loc[f.playlist_id == "p1", "z_title"] == 0).all()
    weights = {"default": {"cooc": 1.0}, "title_only": {"title": 2.0}}
    apply_blend(f, weights)
    p2 = f[f.playlist_id == "p2"]
    np.testing.assert_allclose(p2["blend"], 2 * p2["z_title"], rtol=1e-6)
    p1 = f[f.playlist_id == "p1"]
    np.testing.assert_allclose(p1["blend"], p1["z_cooc"], rtol=1e-6)
    with pytest.raises(ValueError):
        apply_blend(f, {"title_only": {"title": 1.0}})


def test_top_items_alignment_and_padding() -> None:
    f = pd.DataFrame({"playlist_id": ["b", "b", "a"], "item": [7, 3, 1], "s": [0.1, 0.9, 0.5]})
    out = top_items(f, "s", np.array(["a", "b", "c"], dtype=object), 3)
    assert out.tolist() == [[1, -1, -1], [3, 7, -1], [-1, -1, -1]]
