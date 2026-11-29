import numpy as np
import pandas as pd
import pytest

from deezer_apc.data.catalog import Catalog
from deezer_apc.data.embeddings import from_codes
from deezer_apc.domain.grouping import positions_in_runs, within_group_rank
from deezer_apc.domain.scenarios import Scenario
from deezer_apc.features.ranker_features import NON_FEATURES, add_features, feature_columns
from deezer_apc.ranking.ensemble import rank_average
from deezer_apc.ranking.sampling import group_sizes, sample_training_rows
from tests.factories import make_playlists

N = 6


@pytest.fixture()
def setup():
    catalog = Catalog(
        song_ids=np.array([f"s{i}" for i in range(N)], dtype=object),
        artist=np.array([0, 0, 1, 1, -1, 0], np.int32),
        album=np.array([10, 11, 12, 12, 13, 10], np.int32),
        popularity_rank=np.array([0, 10, 1_000_000, 500, 7, 3], np.int32),
    )
    codes = np.array([[100, 0], [90, 10], [0, 100], [10, 90], [0, 0], [100, 5]], np.int8)
    collab = from_codes(codes, np.array([1, 1, 1, 1, 0, 1], bool), np.full(N, 0.5, np.float32))
    queries = make_playlists(
        [[0, 1], []], titles=["t", "x"], scenarios=[Scenario.FIRST5, Scenario.TITLE_ONLY], ids=["a", "b"]
    )
    frame = pd.DataFrame(
        {
            "playlist_id": ["a", "a", "a", "a", "b", "b"],
            "scenario": ["first5"] * 4 + ["title_only"] * 2,
            "item": [2, 3, 4, 5, 0, 1],
            "s_pop": [3.0, 2.0, 1.0, 0.5, 4.0, 1.0],
            "s_cooc": [0.0, 1.0, 0.0, 2.0, 0.0, 0.0],
            "label": [0, 1, 0, 1, 1, 0],
        }
    )
    pop = np.array([5, 4, 3, 2, 1, 0], np.float64)
    return frame, queries, catalog, collab, pop


def test_features_values(setup) -> None:
    frame, queries, catalog, collab, pop = setup
    f = add_features(frame.copy(), queries, ["pop", "cooc"], pop, catalog, collab, None)
    a = f[f.playlist_id == "a"].set_index("item")
    assert a.loc[5, "artist_count"] == 2 and a.loc[5, "artist_share"] == 1.0  # seeds 0,1 both artist 0
    assert a.loc[2, "artist_count"] == 0
    assert a.loc[5, "album_count"] == 1  # album 10 shared with seed 0
    assert a.loc[5, "cos_max"] > 0.99 and a.loc[2, "cos_max"] < 0.2
    assert np.isnan(a.loc[4, "cos_mean"])  # candidate without embedding
    assert a.loc[3, "r_cooc"] == 1 and a.loc[5, "r_cooc"] == 0
    assert a.loc[5, "n_gens_top50"] == 1 and a.loc[2, "n_gens_top50"] == 0  # s_cooc == 0 does not count
    assert f.loc[f["item"] == 2, "pop_meta"].iloc[0] == pytest.approx(1.0)  # 1,000,000 = most popular
    assert f.loc[f["item"] == 0, "is_unranked"].iloc[0] == 1
    b = f[f.playlist_id == "b"]
    assert (b["n_seeds"] == 0).all() and b["cos_mean"].isna().all() and (b["has_title"] == 1).all()
    assert (a["scenario_code"] == 2).all()  # first5


def test_features_never_use_labels(setup) -> None:
    frame, queries, catalog, collab, pop = setup
    one = add_features(frame.copy(), queries, ["pop", "cooc"], pop, catalog, collab, None)
    flipped = frame.copy()
    flipped["label"] = 1 - flipped["label"]
    two = add_features(flipped, queries, ["pop", "cooc"], pop, catalog, collab, None)
    cols = feature_columns(one)
    assert not set(cols) & NON_FEATURES
    assert not {"nb_tracks", "nb_favorites", "nb_distinct_artists", "nb_distinct_albums"} & set(cols)
    pd.testing.assert_frame_equal(one[cols], two[cols])


def test_within_rank() -> None:
    ranks = within_group_rank(np.array([0, 0, 0, 1, 1]), np.array([1.0, 3.0, 2.0, 5.0, 9.0]))
    assert ranks.tolist() == [2, 0, 1, 1, 0]
    assert positions_in_runs(np.array([4, 4, 7, 7, 7, 9])).tolist() == [0, 1, 0, 1, 2, 0]
    assert positions_in_runs(np.array([], np.int64)).tolist() == []


def test_sampling_keeps_positives_and_caps_negatives() -> None:
    frame = pd.DataFrame(
        {
            "playlist_id": ["a"] * 6 + ["b"] * 3,
            "label": [1, 0, 0, 0, 0, 1, 0, 0, 0],  # playlist b has no positive
            "x": range(9),
        }
    )
    rows = sample_training_rows(frame, max_neg=2, seed=0)
    assert set(rows.playlist_id) == {"a"}
    assert rows.label.sum() == 2 and (rows.label == 0).sum() == 2
    assert group_sizes(rows).tolist() == [4]
    again = sample_training_rows(frame, max_neg=2, seed=0)
    pd.testing.assert_frame_equal(rows, again)  # deterministic


def test_rank_average() -> None:
    frame = pd.DataFrame({"playlist_id": ["a"] * 3, "p": [0.9, 0.1, 0.5], "q": [10.0, 30.0, 20.0]})
    score = rank_average(frame, ["p", "q"])
    assert np.argmax(score) in (0, 2) and np.argmin(score) == 1 or score[0] == score[1]
    single = rank_average(frame, ["p"])
    assert np.argsort(-single).tolist() == [0, 2, 1]
