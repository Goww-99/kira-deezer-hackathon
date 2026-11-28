"""NDCG@50, Recall@50 and their harmonic mean, exactly as defined on the challenge page.

For playlist p with hidden tracks T_p and ranked predictions (r_{p,i} = 1 if the i-th prediction is in T_p)::

    DCG@50_p    = sum_{i=1..50} r_{p,i} / log2(i + 1)
    IDCG@50_p   = sum_{i=1..min(50, |T_p|)} 1 / log2(i + 1)
    NDCG@50_p   = DCG@50_p / IDCG@50_p
    Recall@50_p = sum_{i=1..50} r_{p,i} / |T_p|          (denominator |T_p|, not min(50, |T_p|))
    Score       = 2 * NDCG * Recall / (NDCG + Recall)    on the averages over playlists; 0 if either is 0

Two implementations that agree: :func:`evaluate_predictions` on final top-50 lists (what is submitted) and
:func:`evaluate_frame` on a scored candidate frame with a ``label`` column (fast, for tuning).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from deezer_apc.domain.scenarios import EVALUATED_SCENARIOS
from deezer_apc.domain.types import LABEL, N_RECOMMENDATIONS, PLAYLIST_ID, ValidationSplit

DISCOUNT = 1.0 / np.log2(np.arange(2, N_RECOMMENDATIONS + 2))
"""DISCOUNT[i] = 1 / log2(i + 2) for 0-based rank i."""
IDCG = np.concatenate([[0.0], np.cumsum(DISCOUNT)])
"""IDCG[k] = ideal DCG with k relevant tracks (k <= 50)."""


@dataclass(frozen=True)
class ScoreReport:
    """Overall and per-scenario metric values.

    Attributes:
        score, ndcg, recall: overall values (averages over playlists, score = harmonic mean).
        per_scenario: index = scenario key, columns ``ndcg, recall, score, playlists``.
        n_playlists: playlists evaluated.
    """

    score: float
    ndcg: float
    recall: float
    per_scenario: pd.DataFrame
    n_playlists: int

    def scenario_scores(self) -> dict[str, float]:
        """``{scenario: score}``."""
        return {str(k): float(v) for k, v in self.per_scenario["score"].items()}


def harmonic_mean(a: float, b: float) -> float:
    """``2ab / (a + b)``, 0 if either is 0."""
    return 0.0 if a <= 0 or b <= 0 else 2 * a * b / (a + b)


def playlist_metrics(
    predictions: np.ndarray, hidden_offsets: np.ndarray, hidden_items: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Per-playlist NDCG@50 and Recall@50.

    Args:
        predictions: (n, k) int track indices ranked best first, ``-1`` = empty slot; only the first 50
            columns count. Predictions within a row are expected to be distinct.
        hidden_offsets, hidden_items: CSR of the hidden tracks T_p (every playlist must have >= 1).

    Returns:
        ``(ndcg, recall)``, each (n,) float64.
    """
    pred = np.asarray(predictions)[:, :N_RECOMMENDATIONS].astype(np.int64)
    n = len(pred)
    n_hidden = np.diff(hidden_offsets)
    if (n_hidden <= 0).any():
        raise ValueError("every playlist needs at least one hidden track")
    base = np.int64(max(int(hidden_items.max(initial=0)), int(pred.max(initial=0))) + 2)
    hidden_keys = np.sort(np.repeat(np.arange(n, dtype=np.int64), n_hidden) * base + hidden_items)
    pred_keys = np.arange(n, dtype=np.int64)[:, None] * base + pred
    pos = np.clip(np.searchsorted(hidden_keys, pred_keys), 0, len(hidden_keys) - 1)
    hit = (hidden_keys[pos] == pred_keys) & (pred >= 0)
    dcg = (hit * DISCOUNT[: pred.shape[1]]).sum(axis=1)
    ndcg = dcg / IDCG[np.minimum(n_hidden, N_RECOMMENDATIONS)]
    recall = hit.sum(axis=1) / n_hidden
    return ndcg, recall


def evaluate_predictions(predictions: np.ndarray, split: ValidationSplit) -> ScoreReport:
    """Score final top-50 lists (rows aligned with ``split``)."""
    ndcg, recall = playlist_metrics(predictions, split.hidden_offsets, split.hidden_items)
    return summarise(ndcg, recall, split.queries.scenarios)


def evaluate_frame(frame: pd.DataFrame, score_col: str, split: ValidationSplit) -> ScoreReport:
    """Score a candidate frame: top 50 rows per playlist by ``score_col``, hits from ``label``.

    Playlists of ``split`` without any candidate row count as 0.
    """
    codes, uniques = pd.factorize(frame[PLAYLIST_ID].to_numpy())
    order = np.lexsort((-frame[score_col].to_numpy(), codes))
    sorted_codes = codes[order]
    starts = np.r_[0, np.flatnonzero(np.diff(sorted_codes)) + 1]
    rank = np.arange(len(order)) - np.repeat(starts, np.diff(np.r_[starts, len(order)]))
    top = rank < N_RECOMMENDATIONS
    labels = frame[LABEL].to_numpy()[order][top]
    dcg = np.bincount(sorted_codes[top], weights=labels * DISCOUNT[rank[top]], minlength=len(uniques))
    hits = np.bincount(sorted_codes[top], weights=labels, minlength=len(uniques))
    position = pd.Index(uniques).get_indexer(split.queries.ids)
    found = position >= 0
    dcg_all, hits_all = np.zeros(len(split)), np.zeros(len(split))
    dcg_all[found], hits_all[found] = dcg[position[found]], hits[position[found]]
    n_hidden = split.n_hidden
    ndcg = dcg_all / IDCG[np.minimum(n_hidden, N_RECOMMENDATIONS)]
    return summarise(ndcg, hits_all / n_hidden, split.queries.scenarios)


def summarise(ndcg: np.ndarray, recall: np.ndarray, scenarios: np.ndarray) -> ScoreReport:
    """Aggregate per-playlist values into a :class:`ScoreReport` (scenario rows in test order)."""
    frame = pd.DataFrame({"scenario": [str(s) for s in scenarios], "ndcg": ndcg, "recall": recall})
    grouped = frame.groupby("scenario")
    per = grouped[["ndcg", "recall"]].mean()
    per["score"] = [harmonic_mean(a, b) for a, b in zip(per["ndcg"], per["recall"], strict=True)]
    per["playlists"] = grouped.size()
    order = [str(s) for s in EVALUATED_SCENARIOS if str(s) in per.index]
    per = per.loc[order + [s for s in per.index if s not in order]]
    n, r = float(frame["ndcg"].mean()), float(frame["recall"].mean())
    return ScoreReport(harmonic_mean(n, r), n, r, per, len(frame))
