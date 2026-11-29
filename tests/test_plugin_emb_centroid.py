"""Unit tests for the emb_centroid recall plugin (toy data)."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
sys.path.insert(0, str(SCRIPTS))

from recall_plugins import emb_centroid  # noqa: E402
from recall_plugins._toy import toy  # noqa: E402

from deezer_apc.domain.types import ITEM, PLAYLIST_ID  # noqa: E402


def _small_frame():
    ctx, frame = toy()
    return ctx, frame[frame["s"] > -10].reset_index(drop=True)  # 10 rows per playlist: room for new items


def test_injects_new_nearest_tracks_at_position() -> None:
    ctx, frame = _small_frame()
    out = emb_centroid.apply(frame.copy(), ctx, {"n": 3, "pos": 5, "source": "seeds"})
    new = out.iloc[len(frame) :]
    assert len(new) > 0
    for pid, g in new.groupby(PLAYLIST_ID):
        assert len(g) <= 3
        old = set(frame.loc[frame[PLAYLIST_ID] == pid, ITEM])
        assert not (set(g[ITEM]) & old)
        assert not (set(g[ITEM]) & set(ctx.seeds(pid).tolist()))
        assert np.allclose(g["s"].to_numpy(), -4.5 - 1e-3 * np.arange(len(g)))
    # first5 query: the first injected track is the pool track closest to the seed centroid
    seeds = ctx.seeds("q2")
    q = ctx.vectors(seeds).mean(0)
    allowed = np.setdiff1d(np.arange(60), np.r_[seeds, frame.loc[frame[PLAYLIST_ID] == "q2", ITEM]])
    best = allowed[np.argmax(ctx.vectors(allowed) @ q)]
    assert new.loc[new[PLAYLIST_ID] == "q2", ITEM].iloc[0] == best


def test_title_only_falls_back_to_frame_top10() -> None:
    ctx, frame = _small_frame()
    out = emb_centroid.apply(frame.copy(), ctx, {"n": 2, "pos": 45, "source": "seeds"})
    assert (out.iloc[len(frame) :][PLAYLIST_ID] == "q0").sum() == 2  # q0 is title_only (no seeds)


def test_every_grid_setting_runs() -> None:
    ctx, frame = toy()
    for params in emb_centroid.GRID:
        out = emb_centroid.apply(frame.copy(), ctx, dict(params))
        assert list(out.columns) == [PLAYLIST_ID, ITEM, "s"]
        assert len(out) >= len(frame)
