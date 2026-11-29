"""The metric must follow the challenge page exactly (HANDOVER §1).

Until the official evaluator is added to reference/official/, the reference is a literal, loop-based
transcription of the published formula on string ids (`_official_formula` below).
"""

import math

import numpy as np
import pandas as pd
import pytest

from deezer_apc.domain.scenarios import Scenario
from deezer_apc.evaluation.metrics import (
    evaluate_frame,
    evaluate_predictions,
    harmonic_mean,
    playlist_metrics,
)
from tests.factories import make_split


def _official_formula(preds: dict[str, list[str]], truth: dict[str, set[str]]) -> tuple[float, float, float]:
    ndcgs, recalls = [], []
    for pid, hidden in truth.items():
        ranked = preds.get(pid, [])[:50]
        dcg = sum(1 / math.log2(i + 1) for i, t in enumerate(ranked, start=1) if t in hidden)
        idcg = sum(1 / math.log2(i + 1) for i in range(1, min(50, len(hidden)) + 1))
        ndcgs.append(dcg / idcg)
        recalls.append(sum(t in hidden for t in ranked) / len(hidden))
    n, r = sum(ndcgs) / len(ndcgs), sum(recalls) / len(recalls)
    return (0.0 if n == 0 or r == 0 else 2 * n * r / (n + r)), n, r


def _single(pred: list[int], hidden: list[int]) -> tuple[float, float]:
    split = make_split([[]], [hidden])
    ndcg, recall = playlist_metrics(
        np.array([pred + [-1] * (50 - len(pred))]), split.hidden_offsets, split.hidden_items
    )
    return float(ndcg[0]), float(recall[0])


def test_perfect_prediction() -> None:
    assert _single([1, 2], [1, 2]) == pytest.approx((1.0, 1.0))


def test_hit_at_rank_two() -> None:
    ndcg, recall = _single([9, 5], [5])
    assert ndcg == pytest.approx(1 / math.log2(3))
    assert recall == 1.0


def test_recall_denominator_is_all_hidden_tracks() -> None:
    hidden = list(range(60))
    ndcg, recall = _single(list(range(50)), hidden)
    assert ndcg == pytest.approx(1.0)  # IDCG capped at 50 positions
    assert recall == pytest.approx(50 / 60)  # not 50 / 50


def test_only_first_50_count() -> None:
    split = make_split([[]], [[99]])
    pred = np.array([list(range(50)) + [99]])  # the hit is at position 51
    ndcg, recall = playlist_metrics(pred, split.hidden_offsets, split.hidden_items)
    assert ndcg[0] == 0 and recall[0] == 0


def test_score_is_harmonic_mean_of_averages() -> None:
    split = make_split([[], []], [[1], [2, 3]], scenarios=[Scenario.TITLE_ONLY, Scenario.FIRST5])
    pred = np.full((2, 50), -1)
    pred[0, 0] = 1  # playlist 0: ndcg 1, recall 1; playlist 1: nothing
    report = evaluate_predictions(pred, split)
    assert (report.ndcg, report.recall) == pytest.approx((0.5, 0.5))
    assert report.score == pytest.approx(0.5)
    assert report.per_scenario.loc["first5", "score"] == 0.0
    assert list(report.per_scenario.index) == ["title_only", "first5"]  # test order


def test_harmonic_mean_zero() -> None:
    assert harmonic_mean(0.0, 0.7) == 0.0
    assert harmonic_mean(0.5, 0.5) == pytest.approx(0.5)


def test_matches_literal_formula_on_random_cases() -> None:
    rng = np.random.default_rng(1)
    n, n_items = 40, 300
    hidden = [sorted(rng.choice(n_items, rng.integers(1, 80), replace=False).tolist()) for _ in range(n)]
    pred = np.stack([rng.choice(n_items, 50, replace=False) for _ in range(n)])
    pred[3, 10:] = -1  # short list
    split = make_split([[] for _ in range(n)], hidden)
    ours = evaluate_predictions(pred, split)
    ids = [f"p{i}" for i in range(n)]
    official = _official_formula(
        {pid: [str(t) for t in row if t >= 0] for pid, row in zip(ids, pred, strict=True)},
        {pid: {str(t) for t in h} for pid, h in zip(ids, hidden, strict=True)},
    )
    assert (ours.score, ours.ndcg, ours.recall) == pytest.approx(official, abs=1e-12)


def test_frame_and_list_versions_agree() -> None:
    rng = np.random.default_rng(2)
    split = make_split(
        [[] for _ in range(5)], [rng.choice(100, 20, replace=False).tolist() for _ in range(5)]
    )
    rows = []
    for i in range(5):
        cand = rng.choice(100, 70, replace=False)
        scores = rng.random(70)
        hidden = set(split.hidden(i).tolist())
        rows += [(f"p{i}", c, s, int(c in hidden)) for c, s in zip(cand, scores, strict=True)]
    frame = pd.DataFrame(rows, columns=["playlist_id", "item", "s", "label"])
    via_frame = evaluate_frame(frame, "s", split)
    top = frame.sort_values(["playlist_id", "s"], ascending=[True, False]).groupby("playlist_id").head(50)
    pred = np.stack([top[top.playlist_id == f"p{i}"]["item"].to_numpy() for i in range(5)])
    via_lists = evaluate_predictions(pred, split)
    assert via_frame.score == pytest.approx(via_lists.score)


def test_playlist_without_candidates_counts_as_zero() -> None:
    split = make_split([[], []], [[1], [2]])
    frame = pd.DataFrame({"playlist_id": ["p0"], "item": [1], "s": [1.0], "label": [1]})
    assert evaluate_frame(frame, "s", split).ndcg == pytest.approx(0.5)


def test_rejects_playlist_without_hidden_tracks() -> None:
    split = make_split([[]], [[]])
    with pytest.raises(ValueError):
        playlist_metrics(np.zeros((1, 50), int), split.hidden_offsets, split.hidden_items)


def test_recall_at_k_matches_evaluate_frame_and_grows_with_k() -> None:
    from deezer_apc.evaluation.metrics import recall_at_k

    rng = np.random.default_rng(3)
    split = make_split(
        [[] for _ in range(6)], [rng.choice(300, 30, replace=False).tolist() for _ in range(6)]
    )
    rows = []
    for i in range(6):
        cand = rng.choice(300, 150, replace=False)
        hidden = set(split.hidden(i).tolist())
        rows += [(f"p{i}", c, s, int(c in hidden)) for c, s in zip(cand, rng.random(150), strict=True)]
    frame = pd.DataFrame(rows, columns=["playlist_id", "item", "s", "label"])
    table = recall_at_k(frame, "s", split, (50, 100))
    overall = table.loc["overall"]
    assert overall["R@50"] == pytest.approx(evaluate_frame(frame, "s", split).recall)
    assert overall["R@50"] <= overall["R@100"] <= overall["pool"]
    assert overall["pool"] == pytest.approx(
        np.mean([frame[frame.playlist_id == f"p{i}"].label.sum() / 30 for i in range(6)])
    )
