"""Blend generators: z-score each generator's scores inside a playlist, then a weighted sum per scenario.

Z-scores make generators with very different scales comparable. A generator that returned nothing for a
playlist has constant 0 scores there, hence z = 0 (it does not move the ranking).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from deezer_apc.config import TuningSettings
from deezer_apc.domain.types import BLEND, ITEM, PLAYLIST_ID, SCENARIO, ValidationSplit, score_col, z_col
from deezer_apc.evaluation.metrics import evaluate_frame
from deezer_apc.logging_utils import get_logger

log = get_logger(__name__)

DEFAULT_KEY = "default"
EPS = 1e-6


def add_zscores(frame: pd.DataFrame, names: list[str]) -> pd.DataFrame:
    """Add ``z_<name>`` columns (within-playlist z-score of ``s_<name>``, sample std); returns ``frame``."""
    codes = pd.factorize(frame[PLAYLIST_ID].to_numpy())[0]
    counts = np.bincount(codes).astype(np.float64)
    for n in names:
        x = frame[score_col(n)].to_numpy(np.float64)
        mean = np.bincount(codes, weights=x) / counts
        dev = x - mean[codes]
        var = np.bincount(codes, weights=dev * dev) / np.maximum(counts - 1, 1)
        std = np.sqrt(var)[codes]
        frame[z_col(n)] = np.where(std > EPS, dev / (std + EPS), 0.0).astype(np.float32)
    return frame


def apply_blend(
    frame: pd.DataFrame, weights: dict[str, dict[str, float]], out_col: str = BLEND
) -> pd.DataFrame:
    """``out_col`` = sum of weight x z-score, with weights chosen by the row's scenario.

    Args:
        frame: candidate frame with ``scenario`` and ``z_<name>`` columns.
        weights: ``{scenario or "default": {generator: weight}}``; scenarios without an entry use default.
    """
    if DEFAULT_KEY not in weights:
        raise ValueError("blend weights need a 'default' entry")
    scen = frame[SCENARIO].astype(str).to_numpy()
    out = np.zeros(len(frame), np.float32)
    for s in np.unique(scen):
        rows = scen == s
        for name, w in weights.get(s, weights[DEFAULT_KEY]).items():
            if w and z_col(name) in frame:
                out[rows] += np.float32(w) * frame[z_col(name)].to_numpy()[rows]
    frame[out_col] = out
    return frame


def top_items(frame: pd.DataFrame, column: str, ids: np.ndarray, k: int) -> np.ndarray:
    """(len(ids), k) int64 best ``k`` items per playlist by ``column`` (ties by item), ``-1`` padded.

    Rows are aligned with ``ids``; playlists absent from the frame get only ``-1``.
    """
    codes = pd.Index(ids).get_indexer(frame[PLAYLIST_ID].to_numpy())
    if (codes < 0).any():
        raise ValueError("frame contains playlists that are not in ids")
    order = np.lexsort((frame[ITEM].to_numpy(), -frame[column].to_numpy(), codes))
    c = codes[order]
    starts = np.r_[0, np.flatnonzero(np.diff(c)) + 1] if len(c) else np.zeros(0, int)
    rank = np.arange(len(c)) - np.repeat(starts, np.diff(np.r_[starts, len(c)]))
    keep = rank < k
    out = np.full((len(ids), k), -1, np.int64)
    out[c[keep], rank[keep]] = frame[ITEM].to_numpy()[order][keep]
    return out


def tune_weights(
    frame: pd.DataFrame,
    split: ValidationSplit,
    names: list[str],
    start: dict[str, dict[str, float]],
    settings: TuningSettings,
    seed: int,
) -> dict[str, dict[str, float]]:
    """Greedy coordinate search of blend weights, separately for each scenario (vl6 style).

    For each scenario of ``split`` (use Val-A only!), at most ``settings.max_playlists`` playlists are scored;
    each generator weight is tried at every value of ``settings.grid`` for ``settings.rounds`` passes and kept
    if the score improves. A small grid limits overfitting; always confirm the result on Val-B.

    Returns:
        ``{scenario: {generator: weight}}`` plus ``default`` (copied from ``start``).
    """
    rng = np.random.default_rng(seed)
    scenarios = np.array([str(s) for s in split.queries.scenarios])
    result = {DEFAULT_KEY: dict(start[DEFAULT_KEY])}
    for scen in sorted(set(scenarios)):
        index = np.flatnonzero(scenarios == scen)
        if len(index) > settings.max_playlists:
            index = np.sort(rng.choice(index, settings.max_playlists, replace=False))
        sub_split = split.select(index)
        rows = frame[PLAYLIST_ID].isin(set(sub_split.queries.ids)).to_numpy()
        sub = frame.loc[rows, [PLAYLIST_ID, ITEM, "label"]].copy()
        z = {n: frame.loc[rows, z_col(n)].to_numpy() for n in names if z_col(n) in frame}
        weights = {n: float(start.get(scen, start[DEFAULT_KEY]).get(n, 0.0)) for n in z}
        best = _blend_score(sub, z, weights, sub_split)
        for _ in range(settings.rounds):
            for n in z:
                for value in settings.grid:
                    if value == weights[n]:
                        continue
                    trial = {**weights, n: float(value)}
                    score = _blend_score(sub, z, trial, sub_split)
                    if score > best + 1e-6:
                        best, weights = score, trial
        result[scen] = {n: w for n, w in weights.items() if w}
        log.info("  tuned %-13s Val-A score %.4f  weights %s", scen, best, result[scen])
    return result


def _blend_score(sub: pd.DataFrame, z: dict[str, np.ndarray], weights: dict[str, float], split) -> float:
    total = np.zeros(len(sub), np.float32)
    for n, w in weights.items():
        if w:
            total += np.float32(w) * z[n]
    sub["_blend"] = total
    return evaluate_frame(sub, "_blend", split).score
