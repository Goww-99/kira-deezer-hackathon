import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from recall_plugins import pop_tail  # noqa: E402
from recall_plugins._toy import toy  # noqa: E402


def _ranked(df, pid):
    d = df[df["playlist_id"] == pid].sort_values("s", ascending=False)
    return d["item"].to_numpy()


def test_top_k_unchanged_and_popular_tail_moves_up() -> None:
    ctx, frame = toy()
    pid = "q0"
    before = _ranked(frame, pid)
    k = 10
    tail = before[k:]
    best = tail[np.argmax(ctx.pop[tail])]
    out = pop_tail.apply(frame, ctx, {"K": k, "w": 100.0})
    after = _ranked(out, pid)
    assert list(after[:k]) == list(before[:k])
    assert after[k] == best
    assert set(after) == set(before) and len(out) == len(frame)
    assert list(out.columns) == ["playlist_id", "item", "s"]


def test_zero_weight_keeps_order() -> None:
    ctx, frame = toy()
    out = pop_tail.apply(frame, ctx, {"K": 5, "w": 0.0})
    for pid in frame["playlist_id"].unique():
        assert list(_ranked(out, pid)) == list(_ranked(frame, pid))


def test_grid_runs() -> None:
    ctx, frame = toy()
    for params in pop_tail.GRID:
        out = pop_tail.apply(frame, ctx, params)
        assert len(out) == len(frame) and np.isfinite(out["s"]).all()
