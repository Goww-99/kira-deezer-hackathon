"""Unit tests of the artist_cap recall plugin on the toy ctx."""

import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

from deezer_apc.domain.types import ITEM, PLAYLIST_ID

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
sys.path.insert(0, str(SCRIPTS))

from recall_plugins import artist_cap  # noqa: E402
from recall_plugins._toy import toy  # noqa: E402


def _top(out: pd.DataFrame, pid: str, n: int) -> pd.DataFrame:
    sub = out[out[PLAYLIST_ID] == pid].sort_values("s", ascending=False, kind="stable")
    return sub.head(n)


def test_cap_one_gives_distinct_artists() -> None:
    ctx, frame = toy()
    out = artist_cap.apply(frame.copy(), ctx, {"c": 1, "d": 1000, "seed_aware": False})
    assert len(out) == len(frame) and set(out.columns) == {PLAYLIST_ID, ITEM, "s"}
    for pid in frame[PLAYLIST_ID].unique():
        n_art = len(np.unique(ctx.catalog.artist[frame.loc[frame[PLAYLIST_ID] == pid, ITEM].to_numpy()]))
        top = _top(out, pid, n_art)
        arts = ctx.catalog.artist[top[ITEM].to_numpy()]
        assert len(set(arts.tolist())) == n_art  # one track per artist first


def test_seed_aware_relaxes_cap_for_seed_artists() -> None:
    ctx, frame = toy()
    pid = "q3"  # first10: 10 seeds
    seeds_art = ctx.catalog.artist[ctx.seeds(pid)]
    a, cnt = np.unique(seeds_art, return_counts=True)
    fav = int(a[np.argmax(cnt)])
    fp = frame[frame[PLAYLIST_ID] == pid]
    n_fav = int((ctx.catalog.artist[fp[ITEM].to_numpy()] == fav).sum())
    out = artist_cap.apply(frame.copy(), ctx, {"c": 1, "d": 1000, "seed_aware": True})
    o = out[out[PLAYLIST_ID] == pid]
    kept = o[o["s"] > -900]
    n_kept_fav = int((ctx.catalog.artist[kept[ITEM].to_numpy()] == fav).sum())
    assert n_kept_fav == min(n_fav, 1 + int(cnt.max()))


def test_conservative_noop_when_cap_large_and_scen_filter() -> None:
    ctx, frame = toy()
    out = artist_cap.apply(frame.copy(), ctx, {"c": 100, "d": 50})
    m = frame.merge(out, on=[PLAYLIST_ID, ITEM])
    assert np.allclose(m["s_x"], m["s_y"])
    out = artist_cap.apply(frame.copy(), ctx, {"c": 1, "d": 50, "scen": ["title_only"]})
    m = frame.merge(out, on=[PLAYLIST_ID, ITEM])
    changed = set(m.loc[~np.isclose(m["s_x"], m["s_y"]), PLAYLIST_ID])
    assert changed == {"q0"}


def test_speed_large_frame() -> None:
    ctx, frame = toy()
    big = pd.concat([frame] * 2000, ignore_index=True)  # ~360k rows, 6 playlists
    t = time.perf_counter()
    for params in artist_cap.GRID[:2]:
        artist_cap.apply(big, ctx, params)
    assert time.perf_counter() - t < 20
