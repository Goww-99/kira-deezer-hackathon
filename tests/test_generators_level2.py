"""Level 2 generators on a tiny hand-made training set."""

import numpy as np
import pytest

from deezer_apc.candidates.artist import ArtistGenerator
from deezer_apc.candidates.context import Context
from deezer_apc.candidates.ease import EASEGenerator
from deezer_apc.candidates.embedding_knn import EmbeddingKNNGenerator
from deezer_apc.candidates.knn import ItemKNNGenerator, UserKNNGenerator
from deezer_apc.candidates.registry import Resources, make_generators
from deezer_apc.candidates.titles import TitleEncoderGenerator
from deezer_apc.config import CandidateSettings
from deezer_apc.data.embeddings import from_codes
from deezer_apc.domain.scenarios import Scenario
from deezer_apc.domain.types import Query
from tests.factories import make_playlists

N = 10
# two "genres": tracks 0-4 and 5-9
TRAIN = [[0, 1, 2], [0, 1, 3], [1, 2, 4], [0, 2, 3], [5, 6, 7], [5, 6, 8], [6, 7, 9], [5, 7, 8]]
TITLES = ["chill vibes", "chill", "chill mood", "chillout", "rock", "rock classics", "hard rock", "rock"]


@pytest.fixture()
def ctx() -> Context:
    return Context(make_playlists(TRAIN, titles=TITLES), N)


def _q(seeds, title="", scenario=Scenario.TITLE_10) -> Query:
    return Query(0, np.asarray(seeds, np.int64), title, scenario)


def _dense(scores, n=N) -> np.ndarray:
    return scores.gather(np.arange(n)) if hasattr(scores, "gather") else np.asarray(scores)


def _stays_in_genre(scores, seeds) -> None:
    s = _dense(scores)
    s[list(seeds)] = 0
    assert s[:5].sum() > 0 and s[5:].sum() == 0  # seeds from genre A only reach genre A


def test_item_and_user_knn_stay_in_genre(ctx) -> None:
    settings = CandidateSettings()
    for gen in (ItemKNNGenerator(ctx, settings), UserKNNGenerator(ctx, settings)):
        _stays_in_genre(gen.score(_q([0])), [0])
        assert gen.score(_q([])) is None


def test_popularity_damping_lowers_popular_tracks(ctx) -> None:
    damped = ItemKNNGenerator(ctx, CandidateSettings(item_knn_beta=0.0)).score(_q([2]))
    plain = ItemKNNGenerator(ctx, CandidateSettings(item_knn_beta=1.0)).score(_q([2]))
    ratio = damped / np.where(plain > 0, plain, 1)
    assert ratio[0] < ratio[4]  # track 0 (in 3 playlists) is damped more than track 4 (in 1)


def test_ease(ctx) -> None:
    gen = EASEGenerator(ctx, CandidateSettings(ease_top=N, ease_lambda=1.0))
    assert gen.B.shape == (N, N) and np.allclose(np.diag(gen.B), 0)
    scores = gen.score(_q([5, 6]))
    assert (np.diff(scores.indices) > 0).all()
    s = _dense(scores)
    assert s[7] > 0 and s[7] > s[1]  # same-genre track ranked above other-genre track
    small = EASEGenerator(ctx, CandidateSettings(ease_top=3, ease_lambda=1.0))
    assert small.score(_q([9])) is None  # seed outside the EASE tracks


def test_embedding_knn_and_centering(ctx) -> None:
    codes = np.zeros((N, 2), np.int8)
    codes[:5] = [100, 10]  # genre A points one way, genre B slightly off: raw cosines all high
    codes[5:] = [100, -10]
    emb = from_codes(codes, np.ones(N, bool), np.ones(N, np.float32))
    plain = _dense(EmbeddingKNNGenerator(ctx, emb, CandidateSettings(), "emb").score(_q([0])))
    centred = _dense(
        EmbeddingKNNGenerator(ctx, emb, CandidateSettings(), "audio", center=True).score(_q([0]))
    )
    assert plain[6] > 0.9  # without centring, the other genre looks similar
    assert centred[6] == 0 and centred[1] > 0.9  # centring separates the genres
    missing = from_codes(codes, np.zeros(N, bool), np.ones(N, np.float32))
    assert EmbeddingKNNGenerator(ctx, missing, CandidateSettings(), "emb").score(_q([0])) is None


def test_artist(ctx) -> None:
    artist = np.array([0, 0, 0, 1, 1, 2, 2, 2, 3, -1], np.int32)
    gen = ArtistGenerator(ctx, artist, CandidateSettings(artist_top=2))
    s = _dense(gen.score(_q([0, 1])))  # two seeds by artist 0 (tracks 0, 1, 2; equally popular)
    assert s[0] > 0 and s[1] > 0 and s[3] == 0 and s[5] == 0
    assert (s > 0).sum() == 2  # artist_top = 2: only artist 0's top two tracks
    assert gen.score(_q([9])) is None  # missing artist id


def test_title_encoder_finds_similar_titles(ctx) -> None:
    gen = TitleEncoderGenerator(ctx, CandidateSettings(title_model=None, title_min_sim=0.2, title_k=3))
    assert gen.kind == "tfidf"
    gen.prepare([_q([], "chilll vibez")])  # typo: no exact match exists
    s = _dense(gen.score(_q([], "chilll vibez")))
    assert s[:5].sum() > 0 and s[5:].sum() == 0
    assert gen.score(_q([], "")) is None
    assert gen.score(_q([], "zzzzqqqq")) is None  # nothing similar enough


def test_registry_skips_missing_data(ctx) -> None:
    gens = make_generators(["pop", "emb", "audio", "artist"], ctx, CandidateSettings(), Resources())
    assert [g.name for g in gens] == ["pop"]
