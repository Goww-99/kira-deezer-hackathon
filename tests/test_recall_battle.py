"""Smoke tests of the recall battle harness (scripts/recall_battle.py) and of every plugin's contract."""

import sys
import types
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from deezer_apc.config import load_settings
from deezer_apc.domain.types import ITEM, PLAYLIST_ID

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
sys.path.insert(0, str(SCRIPTS))

import recall_battle  # noqa: E402
from recall_plugins import load_plugins  # noqa: E402
from recall_plugins._toy import toy  # noqa: E402


def _boost_popular(frame, ctx, params):
    """Dummy plugin: add pop as a bonus (re-score) and inject one popular non-seed track per playlist."""
    out = frame.copy()
    out["s"] = out["s"] + params["w"] * np.log1p(ctx.pop[out[ITEM].to_numpy()])
    top = int(np.argmax(ctx.pop))
    add = pd.DataFrame({PLAYLIST_ID: out[PLAYLIST_ID].unique(), ITEM: top, "s": 1e6})
    return pd.concat([out, add], ignore_index=True)


@pytest.mark.parametrize("plugin", load_plugins(), ids=lambda m: m.NAME)
def test_plugin_contract(plugin) -> None:
    ctx, frame = toy()
    assert isinstance(plugin.NAME, str) and 1 <= len(plugin.GRID) <= 12
    for params in plugin.GRID:
        out = recall_battle.sanitize(plugin.apply(frame.copy(), ctx, dict(params)), ctx)
        assert list(out.columns) == [PLAYLIST_ID, ITEM, "s"]
        assert set(out[PLAYLIST_ID]) <= set(frame[PLAYLIST_ID])
        assert out[ITEM].between(0, ctx.catalog.n_items - 1).all()


def test_battle_end_to_end(synthetic_config, capsys, monkeypatch) -> None:
    from deezer_apc.pipelines.level5_plus import run_level5

    base = [
        "plus.ranker_playlists=120",
        "plus.chunk_playlists=60",
        "tuning.rounds=1",
        "tuning.grid=[0.0, 1.0]",
        "ranking.lgbm_n_estimators=40",
    ]
    run_level5(load_settings(synthetic_config, base))
    folder = Path(load_settings(synthetic_config, base).output.dir) / "exports"
    path = sorted(folder.glob("ranks_synthetic_2*.parquet"))[-1]
    dummy = types.SimpleNamespace(NAME="dummy", GRID=[{"w": 0.0}, {"w": 0.5}], apply=_boost_popular)
    broken = types.SimpleNamespace(NAME="broken", GRID=[{}], apply=lambda f, c, p: 1 / 0)
    monkeypatch.setattr(recall_battle, "load_plugins", lambda only=None: [dummy, broken])
    args = ["--config", str(synthetic_config), "--input", str(path), "--margin", "-1"]
    for o in base:
        args += ["--set", o]
    assert recall_battle.main(args) == 0
    text = capsys.readouterr().out
    assert "LEADERBOARD" in text and "broken: CRASHED" in text and "VERDICT" in text


def test_clear_caches_empties_plugin_caches() -> None:
    plugins = load_plugins()
    ctx, frame = toy()
    for plug in plugins:
        plug.apply(frame.copy(), ctx, dict(plug.GRID[0]))
    recall_battle.clear_caches(plugins)
    for plug in plugins:
        for name, value in vars(plug).items():
            if name.startswith("_") and "CACHE" in name and isinstance(value, dict):
                assert not value, f"{plug.NAME}.{name} not cleared"


def test_forced_pop_tail_without_album(synthetic_config, capsys) -> None:
    from deezer_apc.pipelines.level5_plus import run_level5

    base = [
        "plus.ranker_playlists=120",
        "plus.chunk_playlists=60",
        "tuning.rounds=1",
        "tuning.grid=[0.0, 1.0]",
        "ranking.lgbm_n_estimators=40",
    ]
    run_level5(load_settings(synthetic_config, base))
    folder = Path(load_settings(synthetic_config, base).output.dir) / "exports"
    path = sorted(folder.glob("ranks_synthetic_2*.parquet"))[-1]
    args = ["--config", str(synthetic_config), "--input", str(path), "--no-album"]
    args += ["--force", 'pop_tail={"K": 20, "w": 5.0}']
    for o in base:
        args += ["--set", o]
    assert recall_battle.main(args) == 0
    text = capsys.readouterr().out
    assert "base (FINAL B export only)" in text and "FORCED" in text and "submission:" in text
