"""Level 5 building blocks: RP3beta, pair features, playlist concat, split exclusion."""

import numpy as np
import pandas as pd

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
