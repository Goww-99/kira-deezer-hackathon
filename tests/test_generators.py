import numpy as np
import pytest

from deezer_apc.candidates.base import cap_rows, make_queries
from deezer_apc.candidates.context import Context
from deezer_apc.candidates.cooccurrence import CooccurrenceGenerator
from deezer_apc.candidates.popularity import PopularityGenerator
from deezer_apc.candidates.registry import make_generators
from deezer_apc.candidates.titles import TitleExactGenerator
from deezer_apc.config import CandidateSettings
from deezer_apc.domain.scenarios import Scenario
from deezer_apc.domain.types import Query
from tests.factories import make_playlists

N_ITEMS = 8


@pytest.fixture()
def ctx() -> Context:
    train = make_playlists(
        [[0, 1, 2], [0, 1, 3], [0, 4], [5, 6], [5, 6, 7]],
        titles=["Chill", "chill!", "rock", "Party", None],
    )
    return Context(train, N_ITEMS)


def _q(seeds, title="", scenario=Scenario.TITLE_10) -> Query:
    return Query(0, np.asarray(seeds, np.int64), title, scenario)


def test_context_counts(ctx) -> None:
    assert ctx.X.shape == (5, N_ITEMS)
    assert ctx.pop.tolist() == [3, 2, 1, 1, 1, 2, 2, 1]
    assert ctx.pop_order[0] == 0
    assert ctx.title_index.keys() == {"chill", "rock", "party"}  # normalised; None excluded
    assert ctx.title_size[ctx.title_index["chill"]] == 2


def test_popularity(ctx) -> None:
    s = PopularityGenerator(ctx).score(_q([]))
    np.testing.assert_allclose(s, np.log1p(ctx.pop))


def test_title_exact(ctx) -> None:
    gen = TitleExactGenerator(ctx, smoothing=1.0)
    s = gen.score(_q([], "chill"))
    values = s.gather(np.arange(N_ITEMS))
    assert values[0] == pytest.approx(2 / 3) and values[2] == pytest.approx(1 / 3) and values[5] == 0
    assert (np.diff(s.indices) > 0).all()  # sorted, unique
    assert gen.score(_q([], "unknown title")) is None
    assert gen.score(_q([], "")) is None


def test_cooccurrence_prefers_tracks_sharing_playlists(ctx) -> None:
    gen = CooccurrenceGenerator(ctx, CandidateSettings(cooc_a=0.0, cooc_b=1.0, cooc_c=0.0))
    s = gen.score(_q([1]))
    # seed 1 is in playlists 0 and 1 -> tracks 0 (x2), 2, 3 (x1); weights halved by 1/(pop^0 + 1)
    assert s[0] == pytest.approx(1.0) and s[2] == pytest.approx(0.5) and s[3] == pytest.approx(0.5)
    assert s[5] == 0 and s[6] == 0
    assert gen.score(_q([])) is None


def test_cooccurrence_ignores_unseen_seed() -> None:
    ctx = Context(make_playlists([[0, 1]]), 4)
    assert CooccurrenceGenerator(ctx, CandidateSettings()).score(_q([3])) is None


def test_cap_rows_keeps_heaviest() -> None:
    rows, w = cap_rows(np.array([10, 11, 12]), np.array([0.1, 0.9, 0.5]), 2)
    assert set(rows.tolist()) == {11, 12}


def test_registry_rejects_unknown(ctx) -> None:
    assert [g.name for g in make_generators(["pop", "title", "cooc"], ctx, CandidateSettings())] == [
        "pop",
        "title",
        "cooc",
    ]
    with pytest.raises(ValueError, match="unknown generator"):
        make_generators(["nope"], ctx, CandidateSettings())


def test_make_queries_requires_scenarios() -> None:
    with pytest.raises(ValueError):
        make_queries(make_playlists([[1]]))
