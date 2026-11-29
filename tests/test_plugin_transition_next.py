"""Unit tests of the transition_next recall plugin on toy data."""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from recall_plugins import transition_next  # noqa: E402
from recall_plugins._toy import toy  # noqa: E402


def test_injects_next_album_track_for_ordered_playlist() -> None:
    ctx, frame = toy()
    pid = "q2"  # first5: seeds are the first 5 tracks of an album in order -> next is the 6th
    seeds = ctx.seeds(pid)
    nxt = int(seeds[-1]) + 1
    frame = frame[~((frame["playlist_id"] == pid) & (frame["item"] == nxt))]
    out = transition_next.apply(frame, ctx, {"W": 3, "N": 3, "P": 10, "L": 1, "w": 0.0})
    rows = out[(out["playlist_id"] == pid) & (out["item"] == nxt)]
    assert len(rows) == 1 and np.isclose(rows["s"].iloc[0], -9.5)
    assert not out[out["playlist_id"] == pid]["item"].isin(seeds).any()


def test_unordered_and_title_only_untouched() -> None:
    ctx, frame = toy()
    out = transition_next.apply(frame, ctx, {"W": 10, "N": 8, "P": 10, "L": 3, "w": 3.0})
    for pid in ("q0", "q5"):  # title_only (no seeds), title_25rand (not ordered)
        a = frame[frame["playlist_id"] == pid].reset_index(drop=True)
        b = out[out["playlist_id"] == pid].reset_index(drop=True)
        assert a.equals(b)


def test_boost_only_keeps_rows() -> None:
    ctx, frame = toy()
    out = transition_next.apply(frame, ctx, {"W": 10, "N": 0, "P": 30, "L": 1, "w": 3.0})
    assert len(out) == len(frame) and (out["s"].to_numpy() >= frame["s"].to_numpy()).all()
    assert (out["s"].to_numpy() > frame["s"].to_numpy()).any()
