"""Smoke test of scripts/rerank_export.py on the synthetic dataset (export from a tiny level-5 run)."""

import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp

from deezer_apc.config import load_settings
from deezer_apc.domain.types import ITEM, PLAYLIST_ID, Playlists

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "rerank_export.py"


def _module():
    spec = importlib.util.spec_from_file_location("rerank_export", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_signals_hand_made() -> None:
    mod = _module()
    # 3 training playlists over 6 tracks; query seeds = {0, 1}
    train = [[0, 1, 4], [0, 5], [2, 3]]
    offsets = np.r_[0, np.cumsum([len(t) for t in train])]
    X = sp.csr_matrix((np.ones(offsets[-1], np.float32), np.concatenate(train), offsets), shape=(3, 6))
    q = Playlists(
        ids=np.array(["q"], object),
        titles_raw=np.array([None], object),
        titles=np.array([""], object),
        has_title=np.array([False]),
        offsets=np.array([0, 2]),
        items=np.array([0, 1], np.int32),
        n_raw_tracks=np.array([2], np.int32),
    )
    rows = pd.DataFrame({PLAYLIST_ID: ["q"] * 3, ITEM: [4, 5, 3], "rank": [0, 1, 2]})
    out = mod.add_signals(rows, q, X, X.tocsc(), lambda i: np.eye(6, dtype=np.float32)[i], cap=10)
    # only playlist 0 shares >= 2 seeds -> track 4 gets share 1.0, tracks 5 / 3 get nothing
    assert out["nb_max"].tolist() == [1.0, 0.0, 0.0]
    assert out["nb_vote"].tolist() == [1.0, 0.0, 0.0]
    assert np.allclose(out["prf"], 0.0)  # orthogonal vectors
    assert out["z_nb_max"].iloc[0] > 0 > out["z_nb_max"].iloc[1]


def test_rerank_end_to_end(synthetic_config, capsys) -> None:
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
    args = ["--config", str(synthetic_config), "--input", str(path), "--k", "100"]
    for o in [*base, "output.champion_margin=-1.0"]:  # force the test branch
        args += ["--set", o]
    assert _module().main(args) == 0
    text = capsys.readouterr().out
    assert "Val-B comparison" in text and "VERDICT: NEW BEST" in text
    subs = list(
        Path(load_settings(synthetic_config, base).output.submissions_dir).glob("submission_rerank_*.csv")
    )
    assert subs and len(pd.read_csv(subs[0])) == 50 * 36
