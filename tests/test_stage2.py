"""Stage 2 (pipelines/stage2.py): exact metric, top-k, merge order, context features, planted signal."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from deezer_apc.config import RankingSettings
from deezer_apc.domain.types import ITEM, LABEL, PLAYLIST_ID
from deezer_apc.evaluation.metrics import evaluate_frame
from deezer_apc.pipelines.stage2 import (
    CONTEXT_COLUMNS,
    S2_COLUMN,
    apc_eval,
    apc_score,
    base_column,
    choose_alpha,
    fit_stage2,
    merge_stage2,
    stage2_features,
    stage2_rows,
    top_k,
)
from tests.factories import make_split


def _frame(sizes: list[int], seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    pid = np.concatenate([[f"p{i}"] * n for i, n in enumerate(sizes)])
    item = np.concatenate([rng.permutation(1000)[:n] for n in sizes])
    return pd.DataFrame(
        {
            PLAYLIST_ID: pid,
            ITEM: item.astype(np.int64),
            "p_lgbm": rng.normal(size=len(pid)).astype(np.float32),
            LABEL: (rng.random(len(pid)) < 0.1).astype(np.int8),
        }
    )


def test_apc_score_matches_evaluate_frame() -> None:
    frame = _frame([80, 30, 120], seed=1)  # one group shorter than 50
    hidden = []
    for i in range(3):
        pos = frame.loc[(frame[PLAYLIST_ID] == f"p{i}") & (frame[LABEL] == 1), ITEM].tolist()
        hidden.append(pos + [5000 + i, 6000 + i])  # hidden tracks missing from the pool still count
    split = make_split([[1]] * 3, hidden)
    split.queries.ids[:] = ["p0", "p1", "p2"]
    expected = evaluate_frame(frame, "p_lgbm", split).score
    codes = pd.Index(split.queries.ids).get_indexer(frame[PLAYLIST_ID])
    got = apc_score(codes, frame[LABEL].to_numpy(), frame["p_lgbm"].to_numpy(), split.n_hidden)
    assert got == pytest.approx(expected, abs=1e-12)
    sizes = frame.groupby(PLAYLIST_ID, sort=False).size().to_numpy()
    name, value, higher = apc_eval(split.n_hidden)(
        frame[LABEL].to_numpy(), frame["p_lgbm"].to_numpy(), None, sizes
    )
    assert (name, higher) == ("apc", True) and value == pytest.approx(expected, abs=1e-12)


def test_top_k_short_groups_and_context() -> None:
    frame = _frame([10, 200, 60])
    idx, rank1 = top_k(frame, "p_lgbm", 50)
    counts = frame.iloc[idx].groupby(PLAYLIST_ID, sort=False).size()
    assert counts.to_dict() == {"p0": 10, "p1": 50, "p2": 50}
    assert rank1.max() == 199 and (rank1[idx] < 50).all()
    artist = np.arange(1000) % 7
    album = np.arange(1000) % 13
    rows = stage2_rows(frame, "p_lgbm", 50, ["p_lgbm"], artist, album, n_low=5, seed=3)
    assert set(CONTEXT_COLUMNS) <= set(rows.top.columns)
    assert rows.low is not None and (rows.low["s1_rank"] >= 50).all()
    assert rows.low.groupby(PLAYLIST_ID).size().to_dict() == {"p1": 5, "p2": 5}
    assert np.isfinite(rows.top["s1_gap50"]).all()  # the short group uses its last rank
    p0 = rows.top[rows.top[PLAYLIST_ID] == "p0"]
    assert p0["s1_gap50"].min() == pytest.approx(0.0, abs=1e-6)
    p1 = rows.top[rows.top[PLAYLIST_ID] == "p1"]
    in50 = p1[p1["s1_rank"] < 50]
    same = artist[in50[ITEM].to_numpy()]
    expected = np.array([(same == a).sum() - 1 for a in same])
    np.testing.assert_array_equal(in50["art_in_top50"].to_numpy(), expected)


def test_merge_keeps_top_set_and_orders() -> None:
    frame = _frame([30, 12])
    k = 10
    idx, rank1 = top_k(frame, "p_lgbm", k)
    combined = -np.arange(len(idx), dtype=np.float64)[::-1]  # reverse the stage-1 order inside the top
    merge_stage2(frame, rank1, idx, combined, k)
    for _pid, g in frame.groupby(PLAYLIST_ID):
        ordered = g.sort_values(S2_COLUMN, ascending=False)
        r1 = rank1[ordered.index.to_numpy()]
        assert set(r1[:k]) == set(range(min(k, len(g))))  # same top-k set
        assert list(r1[:k]) == sorted(r1[:k], reverse=True)  # combined order (reversed)
        assert list(r1[k:]) == sorted(r1[k:])  # stage-1 order below k
        assert g[S2_COLUMN].nunique() == len(g)  # strict order


def test_choose_alpha_one_is_stage_one() -> None:
    frame = _frame([100, 100], seed=4)
    idx, rank1 = top_k(frame, "p_lgbm", 60)
    top = frame.iloc[idx].copy()
    top["s1_rank"] = rank1[idx]
    n_hidden = pd.Series([12, 9], index=["p0", "p1"])
    noise = np.random.default_rng(0).random(len(top)).astype(np.float32)
    alpha, scores = choose_alpha(top, noise, [0.0, 0.5], 60, np.array(["p0", "p1"]), n_hidden)
    codes = pd.Index(["p0", "p1"]).get_indexer(top[PLAYLIST_ID])
    base = apc_score(codes, top[LABEL].to_numpy(), top["p_lgbm"].to_numpy(), n_hidden.to_numpy())
    assert scores[1.0] == pytest.approx(base)
    assert alpha in scores and scores[alpha] == max(scores.values())


def test_base_column_rule() -> None:
    r = RankingSettings()
    assert base_column(r, pd.DataFrame(columns=["p_lgbm", "p_avg"])) == "p_avg"
    assert base_column(r, pd.DataFrame(columns=["p_lgbm", "p_avg", "p_all"])) == "p_all"
    assert "p_s2" not in stage2_features(["blend", "x"], ["p_lgbm", "p_cat"])


def test_planted_signal_beats_noisy_base() -> None:
    """Feature ``x`` predicts the label, the stage-1 score is mostly noise: stage 2 wins out of fold."""
    rng = np.random.default_rng(7)
    n_pl, size = 160, 120
    pid = np.repeat([f"q{i}" for i in range(n_pl)], size)
    x = rng.normal(size=n_pl * size).astype(np.float32)
    label = (x + 0.3 * rng.normal(size=len(x)) > 1.6).astype(np.int8)
    frame = pd.DataFrame(
        {
            PLAYLIST_ID: pid,
            ITEM: np.tile(np.arange(size), n_pl).astype(np.int64),
            "x": x,
            "p_lgbm": (0.2 * x + rng.normal(size=len(x))).astype(np.float32),
            LABEL: label,
        }
    )
    n_hidden = frame.groupby(PLAYLIST_ID)[LABEL].sum().clip(lower=1) + 2
    ids = np.array([f"q{i}" for i in range(n_pl)])
    halves = (
        frame[frame[PLAYLIST_ID].isin(ids[: n_pl // 2])].reset_index(drop=True),
        frame[frame[PLAYLIST_ID].isin(ids[n_pl // 2 :])].reset_index(drop=True),
    )
    r = RankingSettings(
        s2_k=60, s2_low_neg=5, s2_n_estimators=200, s2_early_stopping=30, s2_min_child_samples=20
    )
    artist = np.zeros(size, np.int32)
    with pytest.raises(ValueError):
        fit_stage2(r, 0, (halves[0], halves[0]), ["x"], n_hidden, set(), artist, artist)
    fit = fit_stage2(r, 0, halves, ["x"], n_hidden, set(), artist, artist)
    assert fit.oof[fit.alpha] > fit.oof[1.0] + 0.01 and fit.alpha < 1.0
    for h in halves:
        assert S2_COLUMN in h
    test = frame[frame[PLAYLIST_ID].isin(ids[:20])].reset_index(drop=True)
    fit.apply(test, artist, artist)
    assert test.groupby(PLAYLIST_ID)[S2_COLUMN].nunique().eq(size).all()
