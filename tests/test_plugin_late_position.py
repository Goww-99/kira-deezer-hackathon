"""Unit tests for the late_position recall plugin (toy data)."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
sys.path.insert(0, str(SCRIPTS))

from recall_plugins import late_position  # noqa: E402
from recall_plugins._toy import toy  # noqa: E402


def test_late_position_unordered_untouched_and_ordered_changed() -> None:
    ctx, frame = toy()
    out = late_position.apply(frame.copy(), ctx, {"w": 3.0, "k0": 0, "a": 5.0})
    assert list(out.columns) == ["playlist_id", "item", "s"]
    assert len(out) == len(frame)
    same = np.isclose(out["s"].to_numpy(), frame["s"].to_numpy())
    pid = frame["playlist_id"].to_numpy()
    # title_only (q0, no seeds) and title_25rand (q5, unordered) are untouched
    assert same[np.isin(pid, ["q0", "q5"])].all()
    # first5 (q2) is re-scored
    assert not same[pid == "q2"].all()


def test_late_position_k0_keeps_top() -> None:
    ctx, frame = toy()
    out = late_position.apply(frame.copy(), ctx, {"w": 8.0, "k0": 20, "a": 20.0})
    top = (-frame["s"].to_numpy()) < 20
    assert np.allclose(out["s"].to_numpy()[top], frame["s"].to_numpy()[top])


def test_late_position_prefers_late_tracks() -> None:
    ctx, frame = toy()
    tab = late_position._late_counts(ctx)
    out = late_position.apply(frame.copy(), ctx, {"w": 3.0, "k0": 0, "a": 0.0})
    q = (frame["playlist_id"] == "q3").to_numpy()  # first10 -> threshold 10
    it = frame["item"].to_numpy()[q]
    share = tab[it, 3] / np.maximum(tab[it, 0], 1)
    delta = out["s"].to_numpy()[q] - frame["s"].to_numpy()[q]
    assert np.corrcoef(share, delta)[0, 1] > 0.5
