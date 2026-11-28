"""Generator name -> factory. Add new generators here (one line each)."""

from __future__ import annotations

from collections.abc import Callable

from deezer_apc.candidates.base import Generator
from deezer_apc.candidates.context import Context
from deezer_apc.candidates.cooccurrence import CooccurrenceGenerator
from deezer_apc.candidates.popularity import PopularityGenerator
from deezer_apc.candidates.titles import TitleExactGenerator
from deezer_apc.config import CandidateSettings

Factory = Callable[[Context, CandidateSettings], Generator]

FACTORIES: dict[str, Factory] = {
    "pop": lambda ctx, s: PopularityGenerator(ctx),
    "title": lambda ctx, s: TitleExactGenerator(ctx, s.title_smoothing),
    "cooc": lambda ctx, s: CooccurrenceGenerator(ctx, s),
}


def make_generators(names: list[str], ctx: Context, settings: CandidateSettings) -> list[Generator]:
    """Build generators in the given order.

    Raises:
        ValueError: for an unknown name (lists the known ones).
    """
    unknown = [n for n in names if n not in FACTORIES]
    if unknown:
        raise ValueError(f"unknown generator(s) {unknown}; known: {sorted(FACTORIES)}")
    return [FACTORIES[n](ctx, settings) for n in names]
