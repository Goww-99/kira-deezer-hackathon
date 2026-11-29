"""Unit tests of the cooc_expand recall plugin on the toy ctx."""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from recall_plugins import cooc_expand  # noqa: E402
from recall_plugins._toy import toy  # noqa: E402


def test_injects_only_new_items_at_position() -> None:
    ctx, frame = toy()
    params = {"beta": 0.3, "n": 3, "pos": 10}
    out = cooc_expand.apply(frame.copy(), ctx, params)
    assert list(out.columns) == ["playlist_id", "item", "s"]
    added = out.iloc[len(frame) :]
    assert len(added) > 0
    for pid, grp in added.groupby("playlist_id"):
        assert len(ctx.seeds(pid)) > 0  # playlists without seeds are skipped
        assert len(grp) <= 3
        in_frame = set(frame.loc[frame["playlist_id"] == pid, "item"])
        assert not set(grp["item"]) & in_frame
        assert not set(grp["item"]) & set(ctx.seeds(pid).tolist())
        assert np.all((grp["s"] <= -9.5) & (grp["s"] > -9.6))
    assert "q0" not in set(added["playlist_id"])  # title_only has no seeds
    # original rows untouched; cached rerun is identical
    assert out.iloc[: len(frame)].reset_index(drop=True).equals(frame.reset_index(drop=True))
    again = cooc_expand.apply(frame.copy(), ctx, params)
    assert again.equals(out)


def test_cooccurrence_prefers_album_mates() -> None:
    ctx, _ = toy()
    seeds = ctx.seeds("q2")  # first5: 5 tracks of one album
    items, score = cooc_expand._candidates(ctx, "q2-test", seeds, 0.0)
    assert np.all(np.diff(score) <= 0)
    assert int(items[0]) // 6 == int(seeds[0]) // 6  # the album's 6th track co-occurs most
