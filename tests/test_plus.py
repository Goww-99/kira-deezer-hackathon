"""Level 5 building blocks: RP3beta, pair features, playlist concat, split exclusion."""

import numpy as np
import pandas as pd
import pytest

from deezer_apc.candidates.context import Context
from deezer_apc.candidates.rp3beta import RP3BetaGenerator
from deezer_apc.config import CandidateSettings, ValidationSettings
from deezer_apc.data.catalog import Catalog
from deezer_apc.domain.scenarios import Scenario
from deezer_apc.domain.types import Query, concat_playlists
from deezer_apc.features.pair_features import PAIR_FEATURES, add_pair_features
from deezer_apc.validation.split import build_split
from tests.factories import make_playlists

N = 10
TRAIN = [[0, 1, 2], [0, 1, 3], [1, 2, 4], [0, 2, 3], [5, 6, 7], [5, 6, 8], [6, 7, 9], [5, 7, 8]]


def _q(seeds) -> Query:
    return Query(0, np.asarray(seeds, np.int64), "", Scenario.FIRST5)


def test_rp3beta_stays_in_genre_and_damps_popularity() -> None:
    ctx = Context(make_playlists(TRAIN), N)
    scores = RP3BetaGenerator(ctx, CandidateSettings()).score(_q([0]))
    assert scores[1:5].sum() > 0 and scores[5:].sum() == 0
    plain = RP3BetaGenerator(ctx, CandidateSettings(rp3_beta=0.0)).score(_q([2]))
    damped = RP3BetaGenerator(ctx, CandidateSettings(rp3_beta=1.0)).score(_q([2]))
    ratio = damped / np.where(plain > 0, plain, 1)
    assert ratio[0] < ratio[4]  # track 0 (3 playlists) damped more than track 4 (1 playlist)
    assert RP3BetaGenerator(ctx, CandidateSettings()).score(_q([])) is None


def _catalog() -> Catalog:
    return Catalog(
        song_ids=np.array([f"s{i}" for i in range(N)], dtype=object),
        artist=np.array([0, 0, 0, 1, 1, 2, 2, 2, 3, -1], np.int32),
        album=np.array([0, 0, 1, 2, 3, 4, 4, 5, 6, -1], np.int32),
        popularity_rank=np.ones(N, np.int32),
    )


def test_pair_features_match_brute_force() -> None:
    train = make_playlists(TRAIN)
    ctx = Context(train, N)
    queries = make_playlists([[0, 1], []], scenarios=[Scenario.FIRST5, Scenario.TITLE_ONLY], ids=["a", "b"])
    frame = pd.DataFrame(
        {"playlist_id": ["a"] * 4 + ["b"], "item": [2, 3, 5, 4, 1], "label": [1, 0, 0, 1, 0]}
    )
    out = add_pair_features(frame.copy(), queries, ctx.X, ctx.Xc, ctx.pop, _catalog(), max_rows=100)
    lists = [set(p) for p in TRAIN]
    for row in out[out.playlist_id == "a"].itertuples():
        counts = [sum(row.item in p and s in p for p in lists) for s in (0, 1)]
        assert row.co_max == max(counts) and row.co_last == counts[-1]
        assert row.co_share == np.mean([c > 0 for c in counts])
    a = out[out.playlist_id == "a"].set_index("item")
    assert a.loc[5, "co_max"] == 0 and a.loc[5, "lift_max"] == 0
    assert a.loc[2, "same_artist_last"] == 1 and a.loc[3, "same_artist_last"] == 0  # last seed 1: artist 0
    b = out[out.playlist_id == "b"]
    assert b["co_max"].isna().all() and (b["same_album_last"] == 0).all()  # no seeds: NaN / 0
    flipped = frame.assign(label=1 - frame["label"])
    again = add_pair_features(flipped, queries, ctx.X, ctx.Xc, ctx.pop, _catalog(), max_rows=100)
    pd.testing.assert_frame_equal(out[list(PAIR_FEATURES)], again[list(PAIR_FEATURES)])  # labels unused


def test_pair_features_row_cap() -> None:
    train = make_playlists(TRAIN)
    ctx = Context(train, N)
    queries = make_playlists([[0, 1]], scenarios=[Scenario.FIRST5], ids=["a"])
    frame = pd.DataFrame({"playlist_id": ["a", "a"], "item": [2, 3]})
    capped = add_pair_features(frame.copy(), queries, ctx.X, ctx.Xc, ctx.pop, _catalog(), max_rows=1)
    full = add_pair_features(frame.copy(), queries, ctx.X, ctx.Xc, ctx.pop, _catalog(), max_rows=100)
    assert (capped["co_max"] <= full["co_max"]).all()


def test_concat_playlists() -> None:
    a = make_playlists([[1, 2], [3]], titles=["x", None], ids=["a1", "a2"])
    b = make_playlists([[4, 5, 6]], titles=["y"], ids=["b1"])
    both = concat_playlists([a, b])
    assert list(both.ids) == ["a1", "a2", "b1"]
    assert both.tracks(2).tolist() == [4, 5, 6] and both.tracks(0).tolist() == [1, 2]
    assert both.scenarios is None


def test_split_exclusion() -> None:
    train = make_playlists([list(range(i, i + 30)) for i in range(60)], titles=["t"] * 60)
    first = build_split(train, ValidationSettings(n_val=20, seed=0))
    taken = pd.Index(train.ids).isin(first.queries.ids)
    second = build_split(train, ValidationSettings(n_val=20, seed=1), exclude=taken)
    assert not set(first.queries.ids) & set(second.queries.ids)


def test_val_a_halves_are_disjoint_and_cover_val_a() -> None:
    from deezer_apc.pipelines.level5_plus import val_a_halves
    from tests.factories import make_split

    split = make_split([[]] * 10, [[1]] * 10, parts=["A", "B"] * 5)
    tune, choice = val_a_halves(split, seed=3)
    a_ids = set(split.queries.ids[split.parts == "A"])
    assert tune | choice == a_ids and not tune & choice
    assert abs(len(tune) - len(choice)) <= 1
    assert val_a_halves(split, seed=3) == (tune, choice)  # deterministic


def test_puresvd_generator() -> None:
    from deezer_apc.candidates.svd import PureSVDGenerator

    ctx = Context(make_playlists(TRAIN), N)
    gen = PureSVDGenerator(ctx, CandidateSettings(svd_top=N, svd_factors=2, svd_iter=5))
    scores = gen.score(_q([0, 1]))
    assert (np.diff(scores.indices) > 0).all()
    values = scores.gather(np.arange(N))
    assert values[2] > values[6]  # same genre above the other genre
    assert gen.score(_q([])) is None


@pytest.mark.parametrize(
    ("loss", "metric"), [("QuerySoftMax", "RecallAt:top=50"), ("PairLogit", "NDCG:top=50")]
)
def test_catboost_recall_oriented_settings(loss: str, metric: str) -> None:
    pytest.importorskip("catboost")
    from deezer_apc.config import RankingSettings
    from deezer_apc.ranking.catboost_ranker import predict, train_catboost

    rng = np.random.default_rng(0)
    n = 40 * 30
    frame = pd.DataFrame({"playlist_id": np.repeat([f"p{i}" for i in range(40)], 30), "x": rng.random(n)})
    frame["label"] = (frame["x"] + 0.3 * rng.random(n) > 0.9).astype(int)
    settings = RankingSettings(
        catboost_iterations=20, catboost_depth=3, catboost_loss=loss, catboost_metric=metric
    )
    model = train_catboost(frame.iloc[:900], frame.iloc[900:], ["x"], settings, seed=1)
    assert len(predict(model, frame, ["x"])) == n


def test_model_zoo_and_catboost_bag() -> None:
    pytest.importorskip("catboost")
    from deezer_apc.config import RankingSettings, Settings
    from deezer_apc.pipelines import ranker_common as rc

    rng = np.random.default_rng(0)
    n = 60 * 30
    frame = pd.DataFrame({"playlist_id": np.repeat([f"p{i}" for i in range(60)], 30), "x": rng.random(n)})
    frame["label"] = (frame["x"] + 0.3 * rng.random(n) > 0.9).astype(int)
    ranking = RankingSettings(
        use_catboost=True,
        catboost_iterations=15,
        catboost_depth=3,
        lgbm_n_estimators=15,
        catboost_bag=2,
        zoo=[{"catboost_loss": "QuerySoftMax"}, {"lgbm_num_leaves": 7}, {"max_neg": 10}],
    )
    models = rc.train_models(Settings(ranking=ranking), frame.iloc[:1200], frame.iloc[1200:], ["x"])
    assert len(models.cat_more) == 1 and len(models.zoo) == 3
    assert models.zoo[0][1].lgbm == [] and models.zoo[1][1].cat is None  # only the changed kind is trained
    rc.score(frame, models, ["x"])
    assert {"p_lgbm", "p_cat", "p_avg", "p_zoo0", "p_zoo1", "p_zoo2", "p_all"} <= set(frame.columns)
    assert [rc.column_of(k) for k in ("zoo2", "all models", "CatBoost")] == ["p_zoo2", "p_all", "p_cat"]
    with pytest.raises(KeyError):
        rc.column_of("zoo")


def test_previous_best_and_verdict(tmp_path) -> None:
    from deezer_apc.evaluation.reports import champion_verdict, previous_best

    path = tmp_path / "exp.csv"
    assert previous_best(path, "mac", "s1", (5, 6)) is None
    pd.DataFrame(
        {
            "timestamp": ["t1", "t2", "t3", "t4"],
            "level": [5, 5, 5, 3],
            "experiment": ["5_plus", "tune5:x", "5_plus", "3_ranker"],
            "profile": ["mac", "mac", "other", "mac"],
            "split_id": ["s1"] * 4,
            "score": [0.19, 0.25, 0.30, 0.40],
        }
    ).to_csv(path, index=False)
    best = previous_best(path, "mac", "s1", (5, 6))
    assert (
        best["score"] == pytest.approx(0.19) and best["timestamp"] == "t1"
    )  # tune / other profile / level ignored
    assert "NEW BEST" in champion_verdict(0.195, best, 0.001, "f.csv")
    assert "NOT better" in champion_verdict(0.1905, best, 0.001, "f.csv")
    assert "first run" in champion_verdict(0.1, None, 0.001, "f.csv")


def test_fixed_choice_pins_a_scenario() -> None:
    from deezer_apc.evaluation.metrics import summarise
    from deezer_apc.pipelines.ranker_common import scenario_choice

    scen = np.array(["title_only", "title_only", "first5", "first5"])
    reports = {
        "blend": summarise(np.array([0.1, 0.1, 0.1, 0.1]), np.array([0.1, 0.1, 0.1, 0.1]), scen),
        "CatBoost": summarise(np.array([0.2, 0.2, 0.3, 0.3]), np.array([0.2, 0.2, 0.3, 0.3]), scen),
    }
    assert scenario_choice(reports)["title_only"] == "CatBoost"
    pinned = scenario_choice(reports, {"title_only": "blend", "first5": "missing label"})
    assert pinned["title_only"] == "blend" and pinned["first5"] == "CatBoost"


def test_hard_negatives_are_flagged_top_blend_extras() -> None:
    from deezer_apc.ranking.sampling import HARD_NEG, sample_training_rows, without_hard_negatives

    rng = np.random.default_rng(0)
    frame = pd.DataFrame({"playlist_id": np.repeat(["a", "b"], 50), "blend": rng.random(100)})
    frame["label"] = 0
    frame.loc[[0, 60], "label"] = 1
    plain = sample_training_rows(frame, 5, seed=1)
    rows = sample_training_rows(frame, 5, seed=1, hard_neg=3)
    assert HARD_NEG not in plain and len(rows) == len(plain) + 6
    assert without_hard_negatives(rows).drop(columns=HARD_NEG).equals(plain)  # same random rows
    for pid in ("a", "b"):
        part = rows[rows.playlist_id == pid]
        hard = part[part[HARD_NEG] == 1]
        rest = frame[(frame.playlist_id == pid) & (frame.label == 0)]
        rest = rest[~rest.blend.isin(part[part[HARD_NEG] == 0].blend)]
        assert sorted(hard.blend) == sorted(rest.blend.nlargest(3))  # the best-scored remaining negatives
        assert (hard.label == 0).all()
    assert (rows.playlist_id.to_numpy()[:-1] <= rows.playlist_id.to_numpy()[1:]).all()  # still grouped


def test_sequence_generator_scores_precomputed_top_tracks() -> None:
    from deezer_apc.candidates.builder import top_k
    from deezer_apc.candidates.sequence_gen import SequenceGenerator

    calls = []

    def topk(queries, k):
        calls.append(len(queries))
        out = np.full((len(queries), k), -1, np.int64)
        out[0, :3] = [7, 2, 5]  # best first
        return out

    gen = SequenceGenerator(topk, k=4)
    queries = [_q([0]), Query(1, np.array([1], np.int64), "", Scenario.TITLE_1)]
    gen.prepare(queries)
    assert calls == [2]  # one batched call for all queries
    scores = gen.score(queries[0])
    assert list(top_k(scores, 3, np.zeros(0, np.int64), True)) == [7, 2, 5]
    assert gen.score(queries[1]) is None  # no track for that playlist


ARTIST = np.array(
    [0, 0, 1, 1, 2, 3, 3, 4, 4, 5]
)  # tracks 0-4: artists 0-2 (genre A), 5-9: artists 3-5 (genre B)


def test_artist_affinity_and_related_artist_generator() -> None:
    from deezer_apc.candidates.artist_cooc import ArtistCoocGenerator, artist_affinity

    ctx = Context(make_playlists(TRAIN), N)
    settings = CandidateSettings(artist_cooc_k=5, artist_cooc_tracks=2, artist_cooc_self=0.3)
    scores = artist_affinity(ctx, ARTIST, settings).scores(ARTIST[[0]])
    assert scores[1] > 0 and scores[2] > 0  # artists sharing playlists with artist 0
    assert scores[3] == scores[4] == scores[5] == 0  # the other genre never co-occurs
    gen = ArtistCoocGenerator(ctx, ARTIST, settings)
    out = gen.score(_q([0]))
    assert (np.diff(out.indices) > 0).all()
    values = out.gather(np.arange(N))
    assert values[2] > 0 and values[3] > 0 and (values[5:] == 0).all()  # related artist's tracks only
    assert values[2] > values[1]  # own artist (1 = artist 0) is down-weighted
    assert gen.score(_q([])) is None


def test_artist_features_range_and_nan() -> None:
    from deezer_apc.candidates.artist_cooc import artist_affinity
    from deezer_apc.features.artist_features import add_artist_features, artist_pop_rank

    ctx = Context(make_playlists(TRAIN), N)
    queries = make_playlists([[0], []])
    frame = pd.DataFrame({"playlist_id": ["p0", "p0", "p0", "p1"], "item": [2, 5, 1, 3]})
    queries = queries.__class__(**{**queries.__dict__, "ids": np.array(["p0", "p1"], dtype=object)})
    add_artist_features(frame, queries, artist_affinity(ctx, ARTIST, CandidateSettings()), ARTIST, ctx.pop)
    aff = frame["art_aff"].to_numpy()
    assert 0 < aff[0] <= 1 and aff[1] == 0 and np.isnan(aff[3])  # related / other genre / no seeds
    rank = artist_pop_rank(ARTIST, ctx.pop)
    assert rank[0] in (0, 1) and set(rank[[0, 1]]) == {0.0, 1.0}


def test_late_features_transitions_masking_and_artist() -> None:
    from deezer_apc.features.late_features import LATE_COLUMNS, LateFeatures

    artist = np.array([0, 0, 1, 1, 2, 3, 3, 4, 4, 5])
    late = LateFeatures(make_playlists(TRAIN), N, artist, artist, (0.5, 2.0, 0.3, 50_000))
    queries = make_playlists(
        [[0], [0], [5, 6]], scenarios=[Scenario.FIRST5, Scenario.TITLE_ONLY, Scenario.TITLE_25RAND]
    )
    frame = pd.DataFrame(
        {
            "playlist_id": ["p0"] * 4 + ["p1", "p2"],
            "item": [1, 2, 3, 5, 1, 7],
            "co_last": np.ones(6, np.float32),
        }
    )
    late.add(frame, queries)
    assert set(LATE_COLUMNS) <= set(frame.columns)
    # training: [0,1,2] [0,1,3] [0,2,3] -> after 0: +1 = {1: 2, 2: 1}; within 5: {1: 2, 2: 2, 3: 2}
    assert frame["trans1_last"].tolist()[:4] == [2, 1, 0, 0]
    assert frame["trans5_last"].tolist()[:4] == [2, 2, 2, 0]
    assert frame["fwd_share"].iloc[0] == 1.0 and np.isnan(frame["fwd_share"].iloc[3])  # 1 always after 0
    assert np.isnan(frame["trans1_last"].iloc[4]) and np.isnan(frame["trans1_last"].iloc[5])  # unordered
    assert (
        np.isnan(frame["co_last"].iloc[5]) and frame["co_last"].iloc[0] == 1.0
    )  # *_last masked on 25rand only
    assert 0 < frame["art_aff"].iloc[1] <= 1 and frame["art_aff"].iloc[3] == 0  # related artist / other genre


def test_late_features_cache_gives_identical_counts() -> None:
    from deezer_apc.features.late_features import LateFeatures

    artist = np.array([0, 0, 1, 1, 2, 3, 3, 4, 4, 5])
    late = LateFeatures(make_playlists(TRAIN), N, artist, artist, (0.5, 2.0, 0.3, 50_000))
    for seed in (0, 1, 0, 5, 0):
        cached, plain = late._cached_counts(seed), late._counts(seed)
        for (k1, c1), (k2, c2) in zip(cached, plain, strict=True):
            assert np.array_equal(k1, k2) and np.array_equal(c1, c2)
    assert late._cached_counts.cache_info().hits >= 2
