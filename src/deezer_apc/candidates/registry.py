"""Generator name -> factory. Add new generators here (one line each)."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

from deezer_apc.candidates.artist import ArtistGenerator
from deezer_apc.candidates.artist_cooc import ArtistCoocGenerator
from deezer_apc.candidates.base import Generator
from deezer_apc.candidates.context import Context
from deezer_apc.candidates.cooccurrence import CooccurrenceGenerator
from deezer_apc.candidates.ease import EASEGenerator
from deezer_apc.candidates.embedding_knn import EmbeddingKNNGenerator
from deezer_apc.candidates.knn import ItemKNNGenerator, UserKNNGenerator
from deezer_apc.candidates.popularity import PopularityGenerator
from deezer_apc.candidates.rp3beta import RP3BetaGenerator
from deezer_apc.candidates.sequence_gen import SequenceGenerator, TopK
from deezer_apc.candidates.svd import PureSVDGenerator
from deezer_apc.candidates.titles import TitleEncoderGenerator, TitleExactGenerator
from deezer_apc.config import CandidateSettings
from deezer_apc.data.embeddings import Embeddings
from deezer_apc.logging_utils import get_logger

log = get_logger(__name__)


@dataclass(frozen=True)
class Resources:
    """Catalogue data some generators need (artist codes, embeddings, a sequence model's top-k function)."""

    artist: np.ndarray | None = None
    collab: Embeddings | None = None
    audio: Embeddings | None = None
    sequence: TopK | None = None


Factory = Callable[[Context, CandidateSettings, Resources], Generator | None]


def _emb(ctx: Context, s: CandidateSettings, r: Resources) -> Generator | None:
    return None if r.collab is None else EmbeddingKNNGenerator(ctx, r.collab, s, "emb")


def _audio(ctx: Context, s: CandidateSettings, r: Resources) -> Generator | None:
    return None if r.audio is None else EmbeddingKNNGenerator(ctx, r.audio, s, "audio", center=True)


def _artist(ctx: Context, s: CandidateSettings, r: Resources) -> Generator | None:
    return None if r.artist is None else ArtistGenerator(ctx, r.artist, s)


FACTORIES: dict[str, Factory] = {
    "pop": lambda ctx, s, r: PopularityGenerator(ctx),
    "title": lambda ctx, s, r: TitleExactGenerator(ctx, s.title_smoothing),
    "title_enc": lambda ctx, s, r: TitleEncoderGenerator(ctx, s),
    "cooc": lambda ctx, s, r: CooccurrenceGenerator(ctx, s),
    "item_knn": lambda ctx, s, r: ItemKNNGenerator(ctx, s),
    "user_knn": lambda ctx, s, r: UserKNNGenerator(ctx, s),
    "ease": lambda ctx, s, r: EASEGenerator(ctx, s),
    "emb": _emb,
    "audio": _audio,
    "artist": _artist,
    "rp3": lambda ctx, s, r: RP3BetaGenerator(ctx, s),
    "svd": lambda ctx, s, r: PureSVDGenerator(ctx, s),
    "artist_cooc": lambda ctx, s, r: None if r.artist is None else ArtistCoocGenerator(ctx, r.artist, s),
    "seq": lambda ctx, s, r: None if r.sequence is None else SequenceGenerator(r.sequence, s.n_cand),
}


def make_generators(
    names: list[str], ctx: Context, settings: CandidateSettings, resources: Resources | None = None
) -> list[Generator]:
    """Build generators in the given order; those whose data is missing (e.g. audio) are skipped with a log.

    Raises:
        ValueError: for an unknown name (lists the known ones).
    """
    unknown = [n for n in names if n not in FACTORIES]
    if unknown:
        raise ValueError(f"unknown generator(s) {unknown}; known: {sorted(FACTORIES)}")
    resources = resources or Resources()
    out = []
    for name in names:
        gen = FACTORIES[name](ctx, settings, resources)
        if gen is None:
            log.warning("generator '%s' skipped: its data is not loaded", name)
        else:
            out.append(gen)
    return out
