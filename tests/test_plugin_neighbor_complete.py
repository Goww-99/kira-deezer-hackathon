"""Unit tests of the neighbor_complete recall plugin on the toy ctx."""

import sys
from pathlib import Path

import numpy as np

from deezer_apc.domain.types import ITEM, PLAYLIST_ID

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from recall_plugins import neighbor_complete  # noqa: E402
from recall_plugins._toy import toy  # noqa: E402


def test_injects_new_non_seed_tracks_at_position() -> None:
    ctx, frame = toy()
    params = {"T": 0.5, "N": 3, "P": 20, "p": 4}
    out = neighbor_complete.apply(frame.copy(), ctx, params)
    assert list(out.columns) == [PLAYLIST_ID, ITEM, "s"]
    assert len(out) > len(frame)  # some new candidates were added
    old = set(zip(frame[PLAYLIST_ID], frame[ITEM], strict=True))
    new = out[[(pid, it) not in old for pid, it in zip(out[PLAYLIST_ID], out[ITEM], strict=True)]]
    for pid, grp in new.groupby(PLAYLIST_ID):
        seeds = set(ctx.seeds(pid).tolist())
        assert len(seeds) >= 2 and not seeds & set(grp[ITEM].tolist())
        assert len(grp) <= 3 and grp[ITEM].is_unique
        assert np.allclose(grp["s"].to_numpy(), -19.5, atol=0.01)
    # title_only / title_1 playlists (< 2 seeds) are untouched
    for pid in ("q0", "q1"):
        assert (out[PLAYLIST_ID] == pid).sum() == (frame[PLAYLIST_ID] == pid).sum()


def test_first5_gets_album_mates_from_near_duplicates() -> None:
    ctx, frame = toy()
    out = neighbor_complete.apply(frame.copy(), ctx, {"T": 0.7, "N": 10, "P": 40, "p": 4})
    seeds = ctx.seeds("q2")  # first 5 tracks of an album; fit playlists hold whole albums
    sixth = int(seeds.min()) // 6 * 6 + 5
    in_frame = ((frame[PLAYLIST_ID] == "q2") & (frame[ITEM] == sixth)).any()
    in_out = ((out[PLAYLIST_ID] == "q2") & (out[ITEM] == sixth)).any()
    assert in_frame or in_out
