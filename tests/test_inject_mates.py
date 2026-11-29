"""Tests of scripts/inject_mates.py: hand-made mates / injection, and an end-to-end run on synthetic data."""

import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd

from deezer_apc.config import load_settings
from deezer_apc.domain.types import ITEM, PLAYLIST_ID, Playlists

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "inject_mates.py"


def _module():
    spec = importlib.util.spec_from_file_location("inject_mates", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_mates_and_inject() -> None:
    mod = _module()
    album = np.array([0, 0, 0, 0, 1, 1, -1], np.int32)  # tracks 0-3 album 0, 4-5 album 1, 6 no album
    pop = np.array([5, 9, 1, 7, 3, 8, 0], np.float32)
    q = Playlists(
        ids=np.array(["q"], object),
        titles_raw=np.array([None], object),
        titles=np.array([""], object),
        has_title=np.array([False]),
        offsets=np.array([0, 3]),
        items=np.array([0, 1, 4], np.int32),  # 2 seeds of album 0, 1 of album 1
        n_raw_tracks=np.array([3], np.int32),
    )
    exported = {"q": np.array([2], np.int64)}  # track 2 already ranked by the export
    cands = mod.mates(q, np.array(["q"], object), exported, mod.Groups(album, pop), pop, cap=10)
    assert cands[ITEM].tolist() == [3, 5]  # album 0 (2 seeds) first, then album 1; seeds / exported dropped
    assert cands["c"].tolist() == [2, 1]
    base = pd.DataFrame({PLAYLIST_ID: ["q"] * 3, ITEM: [10, 11, 12], "s": [0.0, -1.0, -2.0]})
    out = mod.inject(base, cands, (2, 5, 1))  # m=2: only track 3, inserted before rank 1
    order = out.sort_values("s", ascending=False)[ITEM].tolist()
    assert order == [10, 3, 11, 12]
    assert len(mod.inject(base, cands, mod.NONE)) == 3
    # promotion: candidate 12 is also an export row -> it moves up, never appears twice
    idx = pd.Index(["q"])
    keyed = mod.add_key(base, idx)
    promo = mod.add_key(pd.DataFrame({PLAYLIST_ID: ["q"], ITEM: [12], "c": [3], "j": [0]}), idx)
    out = mod.inject(keyed, promo, (1, 1, 0)).sort_values("s", ascending=False)
    assert out[ITEM].tolist() == [12, 10, 11]


def test_inject_end_to_end(synthetic_config, capsys) -> None:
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
    args = ["--config", str(synthetic_config), "--input", str(path)]
    for o in [*base, "output.champion_margin=-1.0"]:
        args += ["--set", o]
    assert _module().main(args) == 0
    text = capsys.readouterr().out
    assert "share of ALL hidden tracks" in text and "Injection on Val-B" in text and "VERDICT" in text


def test_album_check_runs(synthetic_config, capsys) -> None:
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
    spec = importlib.util.spec_from_file_location("album_check", SCRIPT.with_name("album_check.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    args = ["--config", str(synthetic_config), "--input", str(path)]
    for o in base:
        args += ["--set", o]
    assert mod.main(args) == 0
    assert "val_album_ge3" in capsys.readouterr().out


def test_mates_last_seeds_and_fixed(synthetic_config, capsys) -> None:
    mod = _module()
    album = np.array([0, 0, 1, 1, 1, 0], np.int32)
    pop = np.ones(6, np.float32)
    q = Playlists(
        ids=np.array(["q"], object),
        titles_raw=np.array([None], object),
        titles=np.array([""], object),
        has_title=np.array([False]),
        offsets=np.array([0, 3]),
        items=np.array([0, 1, 2], np.int32),  # order: album 0, album 0, album 1 (last)
        n_raw_tracks=np.array([3], np.int32),
        scenarios=np.array(["first5"], object),
    )
    ids = np.array(["q"], object)
    every = mod.mates(q, ids, {}, mod.Groups(album, pop), pop, cap=10)
    last1 = mod.mates(q, ids, {}, mod.Groups(album, pop), pop, cap=10, last=1)
    assert dict(zip(every[ITEM], every["c"], strict=True)) == {5: 2, 3: 1, 4: 1}
    assert sorted(last1[ITEM].tolist()) == [3, 4]  # only the last seed's album counts
    unordered = Playlists(**{**q.__dict__, "scenarios": np.array(["title_25rand"], object)})
    assert len(mod.mates(unordered, ids, {}, mod.Groups(album, pop), pop, cap=10, last=1)) == 0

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
    args = [
        "--config",
        str(synthetic_config),
        "--input",
        str(path),
        "--sources",
        "album,album_last2",
        "--fixed",
        "album=1,3,5",
    ]
    for o in [*base, "output.champion_margin=-1.0"]:
        args += ["--set", o]
    assert mod.main(args) == 0
    text = capsys.readouterr().out
    assert "album_last2 protect<300" in text and "VERDICT" in text
