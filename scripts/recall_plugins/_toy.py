"""Tiny synthetic Ctx + frame for plugin unit tests (no files, runs in milliseconds).

    from recall_plugins._toy import toy
    ctx, frame = toy()

- 60 tracks; album = item // 6, artist = item // 12; collaborative vectors random but album-mates similar.
- 80 fit playlists built from 2-3 albums each, in album order (so co-occurrence / transitions are meaningful),
  titles 'rock' / 'chill' / 'party'.
- 6 queries: title_only, title_1, first5, first10, title_10, title_25rand (playlist ids 'q0'..'q5').
- frame: 30 candidate rows per query (seeds excluded), ``s`` = minus a random rank.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from deezer_apc.data.catalog import Catalog
from deezer_apc.domain.types import ITEM, PLAYLIST_ID, Playlists

from . import Ctx, build_ctx

N_ITEMS = 60
TITLES = ("rock", "chill", "party")
SCENARIOS = (
    ("title_only", 0, True),
    ("title_1", 1, True),
    ("first5", 5, False),
    ("first10", 10, False),
    ("title_10", 10, True),
    ("title_25rand", 25, True),
)


def _playlists(lists, titles, ids, scenarios=None) -> Playlists:
    offsets = np.r_[0, np.cumsum([len(x) for x in lists])].astype(np.int64)
    items = np.concatenate([np.asarray(x, np.int32) for x in lists]) if lists else np.zeros(0, np.int32)
    t = np.array(titles, object)
    return Playlists(
        ids=np.array(ids, object),
        titles_raw=np.array([x or None for x in titles], object),
        titles=t,
        has_title=np.array([bool(x) for x in titles]),
        offsets=offsets,
        items=items,
        n_raw_tracks=np.array([len(x) for x in lists], np.int32),
        scenarios=None if scenarios is None else np.array(scenarios, object),
    )


def toy(seed: int = 0) -> tuple[Ctx, pd.DataFrame]:
    """(ctx, frame) for unit tests."""
    rng = np.random.default_rng(seed)
    album = (np.arange(N_ITEMS) // 6).astype(np.int32)
    artist = (np.arange(N_ITEMS) // 12).astype(np.int32)
    catalog = Catalog(
        song_ids=np.array([f"s{i:03d}" for i in range(N_ITEMS)], object),
        artist=artist,
        album=album,
        popularity_rank=rng.integers(0, 1000, N_ITEMS).astype(np.int32),
    )
    centers = rng.normal(size=(10, 8))
    vec = centers[album] + 0.3 * rng.normal(size=(N_ITEMS, 8))
    vec = (vec / np.linalg.norm(vec, axis=1, keepdims=True)).astype(np.float32)
    fit_lists, fit_titles = [], []
    for j in range(80):
        albums = rng.choice(10, size=rng.integers(2, 4), replace=False)
        fit_lists.append(np.concatenate([np.arange(a * 6, a * 6 + 6) for a in albums]))
        fit_titles.append(TITLES[j % 3])
    fit = _playlists(fit_lists, fit_titles, [f"f{j}" for j in range(80)])
    q_lists, q_titles, q_scen = [], [], []
    for name, k, has_title in SCENARIOS:
        full = np.concatenate([np.arange(a * 6, a * 6 + 6) for a in rng.choice(10, 6, replace=False)])
        seeds = rng.choice(full, k, replace=False) if name == "title_25rand" else full[:k]
        q_lists.append(seeds)
        q_titles.append(TITLES[len(q_lists) % 3] if has_title else "")
        q_scen.append(name)
    queries = _playlists(q_lists, q_titles, [f"q{i}" for i in range(6)], q_scen)
    ctx = build_ctx(queries, fit, catalog, lambda idx: vec[np.asarray(idx, np.int64)])
    rows = []
    for i in range(6):
        pool = np.setdiff1d(np.arange(N_ITEMS), q_lists[i])
        pick = rng.choice(pool, min(30, len(pool)), replace=False)
        rows.append(
            pd.DataFrame(
                {
                    PLAYLIST_ID: f"q{i}",
                    ITEM: pick.astype(np.int64),
                    "s": -np.arange(len(pick), dtype=np.float64),
                }
            )
        )
    return ctx, pd.concat(rows, ignore_index=True)
