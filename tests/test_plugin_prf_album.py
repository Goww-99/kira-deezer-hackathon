"""Unit tests for the prf_album recall plugin (toy data)."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from recall_plugins import prf_album  # noqa: E402
from recall_plugins._toy import toy  # noqa: E402


def test_contract_shapes() -> None:
    ctx, frame = toy()
    assert prf_album.NAME == "prf_album" and 1 <= len(prf_album.GRID) <= 12
    for params in prf_album.GRID:
        out = prf_album.apply(frame.copy(), ctx, dict(params))
        assert list(out.columns) == ["playlist_id", "item", "s"]
        assert len(out) >= len(frame)


def test_injects_confident_album_tracks_at_position() -> None:
    ctx, _ = toy()
    # title_only playlist q0 (no seeds): top-3 predictions are all from album 0 (tracks 0..5).
    frame = pd.DataFrame(
        {"playlist_id": "q0", "item": np.array([0, 1, 2, 30, 40, 50], np.int64), "s": -np.arange(6.0)}
    )
    out = prf_album.apply(frame, ctx, {"K": 3, "m": 3, "N": 2, "P": 4})
    new = out.iloc[len(frame) :]
    assert len(new) == 2
    assert set(new["item"]) <= {3, 4, 5}
    assert np.allclose(new["s"].to_numpy(), [-3.5, -3.501])
    # Below the threshold nothing is injected.
    out2 = prf_album.apply(frame, ctx, {"K": 3, "m": 4, "N": 2, "P": 4})
    assert len(out2) == len(frame)


def test_never_injects_seeds() -> None:
    ctx, frame = toy()
    out = prf_album.apply(frame, ctx, {"K": 20, "m": 2, "N": 10, "P": 40})
    new = out.iloc[len(frame) :]
    for pid, grp in new.groupby("playlist_id"):
        assert not set(grp["item"]) & set(ctx.seeds(pid).tolist())
        assert not set(grp["item"]) & set(frame.loc[frame["playlist_id"] == pid, "item"])
