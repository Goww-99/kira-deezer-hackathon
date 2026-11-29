"""Unit tests for the seed_artist_top recall plugin (toy data)."""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from recall_plugins import seed_artist_top  # noqa: E402
from recall_plugins._toy import toy  # noqa: E402


def test_inject_title_1_adds_seed_artist_tracks_at_position() -> None:
    ctx, frame = toy()
    params = {"mode": "inject", "a": 1, "N": 3, "P": 15, "scen": ("title_1",), "min_co": 1}
    out = seed_artist_top.apply(frame.copy(), ctx, params)
    assert len(out) > len(frame)
    new = out.iloc[len(frame) :]
    assert set(new["playlist_id"]) == {"q1"}  # only the title_1 query
    seed_artist = ctx.catalog.artist[ctx.seeds("q1")[0]]
    assert (ctx.catalog.artist[new["item"].to_numpy()] == seed_artist).all()
    assert np.allclose(new["s"].to_numpy(), -14.5 - np.arange(len(new)) * 1e-3)
    assert not np.isin(new["item"], ctx.seeds("q1")).any()


def test_boost_only_raises_scores() -> None:
    ctx, frame = toy()
    out = seed_artist_top.apply(frame.copy(), ctx, {"mode": "boost", "a": 1, "w": 5.0})
    assert len(out) == len(frame)
    assert (out["s"].to_numpy() >= frame["s"].to_numpy()).all()
    assert (out["s"].to_numpy() > frame["s"].to_numpy()).any()
