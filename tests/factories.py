"""Small hand-made objects for unit tests."""

from __future__ import annotations

import numpy as np

from deezer_apc.domain.scenarios import Scenario
from deezer_apc.domain.text import has_title, normalise_title
from deezer_apc.domain.types import Playlists, ValidationSplit, csr_from_lists


def make_playlists(
    lists: list[list[int]],
    titles: list[str | None] | None = None,
    scenarios: list[Scenario] | None = None,
    ids: list[str] | None = None,
) -> Playlists:
    """Playlists from python lists (ids default to "p0", "p1", ...)."""
    titles = titles if titles is not None else [None] * len(lists)
    offsets, items = csr_from_lists([np.asarray(x, np.int32) for x in lists])
    return Playlists(
        ids=np.array(ids or [f"p{i}" for i in range(len(lists))], dtype=object),
        titles_raw=np.array(titles, dtype=object),
        titles=np.array([normalise_title(t) for t in titles], dtype=object),
        has_title=np.array([has_title(t) for t in titles], bool),
        offsets=offsets,
        items=items,
        n_raw_tracks=np.array([len(x) for x in lists], np.int32),
        scenarios=None if scenarios is None else np.array(scenarios, dtype=object),
    )


def make_split(
    seeds: list[list[int]],
    hidden: list[list[int]],
    scenarios: list[Scenario] | None = None,
    parts: list[str] | None = None,
) -> ValidationSplit:
    """A validation split from python lists."""
    scenarios = scenarios or [Scenario.TITLE_10] * len(seeds)
    queries = make_playlists(seeds, titles=["t"] * len(seeds), scenarios=scenarios)
    offsets, items = csr_from_lists([np.asarray(x, np.int32) for x in hidden])
    return ValidationSplit(queries, offsets, items, np.array(parts or ["B"] * len(seeds), dtype=object))
