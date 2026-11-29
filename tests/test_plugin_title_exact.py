"""Unit tests for the title_exact recall plugin (toy data)."""

import sys
from pathlib import Path

import numpy as np

from deezer_apc.domain.types import ITEM, PLAYLIST_ID

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from recall_plugins import title_exact  # noqa: E402
from recall_plugins._toy import toy  # noqa: E402


def _title_counts(ctx, title: str) -> dict[int, int]:
    rows = np.flatnonzero(np.asarray(ctx.fit.titles) == title)
    uniq, cnt = np.unique(ctx.X[rows].indices, return_counts=True)
    return dict(zip(uniq.tolist(), cnt.tolist(), strict=True))


def test_injects_top_exact_title_tracks_for_title_only() -> None:
    ctx, frame = toy()
    params = {"scen": ("title_only",), "n": 5, "p": 10, "w": 0.0}
    out = title_exact.apply(frame.copy(), ctx, params)
    assert list(out.columns) == [PLAYLIST_ID, ITEM, "s"]
    # only the title_only playlist (q0) changes
    others = out[out[PLAYLIST_ID] != "q0"].reset_index(drop=True)
    assert others.equals(frame[frame[PLAYLIST_ID] != "q0"].reset_index(drop=True))
    q0_before = set(frame.loc[frame[PLAYLIST_ID] == "q0", ITEM])
    q0 = out[out[PLAYLIST_ID] == "q0"]
    new = q0[~q0[ITEM].isin(q0_before)]
    assert 1 <= len(new) <= 5
    assert np.allclose(new["s"], -9.5, atol=0.01)
    # injected tracks are the most frequent ones among fit playlists with the same title
    counts = _title_counts(ctx, ctx.title("q0"))
    candidates = sorted((c for i, c in counts.items() if i not in q0_before), reverse=True)
    assert sorted((counts[i] for i in new[ITEM]), reverse=True) == candidates[: len(new)]


def test_boost_raises_frequent_tracks_and_grid_runs() -> None:
    ctx, frame = toy()
    out = title_exact.apply(frame.copy(), ctx, {"scen": title_exact.ALL_TITLED, "n": 0, "w": 10.0})
    assert len(out) == len(frame)
    merged = frame.merge(out, on=[PLAYLIST_ID, ITEM], suffixes=("_a", "_b"))
    assert (merged["s_b"] >= merged["s_a"]).all() and (merged["s_b"] > merged["s_a"]).any()
    assert 1 <= len(title_exact.GRID) <= 12
    for params in title_exact.GRID:
        res = title_exact.apply(frame.copy(), ctx, dict(params))
        assert res[ITEM].between(0, ctx.catalog.n_items - 1).all()
