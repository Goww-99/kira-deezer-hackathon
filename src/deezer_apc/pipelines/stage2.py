"""Stage 2 (``ranking.s2_enable``): a second LightGBM re-orders each playlist's stage-1 top ``s2_k``.

Why: the stage-1 rankers train on positives + random negatives (~37 % positives) and early-stop on the same
kind of sampled rows, but are judged on ~1,000 candidates with ~2 % positives. They never see the hard
calls around rank 50. Stage 2 trains on the **full Val-A pools** (the stage-1 top ``k`` plus ``s2_low_neg``
random rows below it), which the stage-1 rankers never trained on, with list-context features
that no stage-1 feature has (score gaps to rank 50, model disagreement, artist / album redundancy
inside the list).

Cross-fitting: Val-A is split into the two halves of :func:`level5_plus.val_a_halves`. Fold 1 trains on half 1
and early-stops on half 2's top ``k`` with the exact challenge metric (:func:`apc_eval`, ``|hidden|`` as the
recall denominator); fold 2 the reverse. Out-of-fold predictions give an honest Val-A estimate, used to pick
``alpha`` (mix with the stage-1 order; ``alpha = 1`` = stage 1 only, always allowed). Val-B and the test get
the rank average of every fold model. Val-B is never used to train, stop or choose.

Result column ``p_s2``: the top ``k`` in the combined order (values ``k+1 .. 2k``), every other row in stage-1
order below them (values ``<= 0``), so the order is strict and rank exports beyond ``k`` keep stage 1.
"""

from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass, replace

import numpy as np
import pandas as pd

from deezer_apc.config import RankingSettings
from deezer_apc.domain.grouping import positions_in_runs, within_group_rank
from deezer_apc.domain.types import ITEM, LABEL, N_RECOMMENDATIONS, PLAYLIST_ID
from deezer_apc.evaluation.metrics import DISCOUNT, IDCG, harmonic_mean
from deezer_apc.logging_utils import get_logger
from deezer_apc.ranking import lgbm

log = get_logger(__name__)
S2_COLUMN = "p_s2"
BASE_ORDER = ("p_all", "p_avg", "p_lgbm")
MODEL_COLUMNS = ("p_lgbm", "p_cat")
ZOO_PREFIX = "p_zoo"
CONTEXT_COLUMNS = (
    "s1_rank",
    "s1_rank_frac",
    "s1_z",
    "s1_gap50",
    "s1_gap_top",
    "rank_std",
    "art_in_top50",
    "alb_in_top50",
    "art_in_topk",
    "art_order",
    "poprank_in_list",
    "grp_size",
)
EPS = 1e-6


def base_column(settings: RankingSettings, frame: pd.DataFrame) -> str:
    """Stage-1 column stage 2 starts from: ``s2_base``, or with ``auto`` p_all, else p_avg, else p_lgbm."""
    if settings.s2_base != "auto":
        if settings.s2_base not in frame:
            raise KeyError(f"ranking.s2_base={settings.s2_base!r} is not a scored column")
        return settings.s2_base
    return next(c for c in BASE_ORDER if c in frame)


def model_columns(frame: pd.DataFrame) -> list[str]:
    """Per-model stage-1 score columns present (their ranks become features)."""
    zoo = sorted(
        (c for c in frame.columns if c.startswith(ZOO_PREFIX) and c[len(ZOO_PREFIX) :].isdigit()),
        key=lambda c: int(c[len(ZOO_PREFIX) :]),
    )
    return [c for c in MODEL_COLUMNS if c in frame] + zoo


def stage2_features(features: list[str], models: list[str]) -> list[str]:
    """Explicit stage-2 inputs: the stage-1 inputs + context columns + one rank per model (never ``p_*``)."""
    return [*features, *CONTEXT_COLUMNS, *(f"r_{c}" for c in models)]


def top_k(frame: pd.DataFrame, column: str, k: int) -> tuple[np.ndarray, np.ndarray]:
    """``(top_idx, rank1)``: positions of each playlist's best ``k`` rows (grouped, best first) and the
    0-based stage-1 rank of every row (ties by item, as :func:`candidates.blend.top_items`)."""
    codes = pd.factorize(frame[PLAYLIST_ID].to_numpy())[0]
    order = np.lexsort((frame[ITEM].to_numpy(), -frame[column].to_numpy(), codes))
    pos = positions_in_runs(codes[order])
    rank1 = np.empty(len(frame), np.float32)
    rank1[order] = pos
    return order[pos < k], rank1


@dataclass
class Stage2Rows:
    """Stage-2 rows of one set of playlists: the top ``k`` (``top``) and optional low negatives (``low``)."""

    top: pd.DataFrame
    low: pd.DataFrame | None
    top_idx: np.ndarray
    rank1: np.ndarray


def stage2_rows(
    rows: pd.DataFrame,
    column: str,
    k: int,
    models: list[str],
    artist: np.ndarray,
    album: np.ndarray,
    n_low: int = 0,
    seed: int = 0,
) -> Stage2Rows:
    """Top ``k`` rows per playlist (+ ``n_low`` random rows below ``k``) with the context features added."""
    codes = pd.factorize(rows[PLAYLIST_ID].to_numpy())[0]
    top_idx, rank1 = top_k(rows, column, k)
    pool = np.bincount(codes)
    ranks = {c: within_group_rank(codes, rows[c].to_numpy()) for c in models}
    pop_rank = within_group_rank(codes, rows["pop_train"].to_numpy()) if "pop_train" in rows else None
    low_idx = np.zeros(0, np.int64)
    if n_low > 0:
        below = np.flatnonzero(rank1 >= k)
        noise = np.random.default_rng(seed).random(len(below))
        below = below[np.lexsort((noise, codes[below]))]
        low_idx = below[positions_in_runs(codes[below]) < n_low]

    def build(idx: np.ndarray) -> pd.DataFrame:
        out = rows.iloc[idx].copy()
        out["s1_rank"] = rank1[idx]
        out["s1_rank_frac"] = (rank1[idx] / pool[codes[idx]]).astype(np.float32)
        out["grp_size"] = pool[codes[idx]].astype(np.float32)
        for c in models:
            out[f"r_{c}"] = ranks[c][idx]
        out["rank_std"] = (
            np.std(np.stack([ranks[c][idx] for c in models]), axis=0).astype(np.float32)
            if len(models) > 1
            else np.float32(0.0)
        )
        out["poprank_in_list"] = pop_rank[idx] if pop_rank is not None else np.float32(np.nan)
        return out

    top = build(top_idx)
    score = rows[column].to_numpy().astype(np.float64)
    ctx = _ListContext(
        codes[top_idx], rank1[top_idx], score[top_idx], rows[ITEM].to_numpy()[top_idx], artist, album
    )
    ctx.fill_top(top)
    low = None
    if len(low_idx):
        low = build(low_idx)
        ctx.fill_low(low, codes[low_idx], score[low_idx], rows[ITEM].to_numpy()[low_idx])
    return Stage2Rows(top, low, top_idx, rank1)


class _ListContext:
    """Score gaps and artist / album redundancy relative to each playlist's stage-1 top rows."""

    def __init__(
        self,
        codes: np.ndarray,
        rank: np.ndarray,
        score: np.ndarray,
        item: np.ndarray,
        artist: np.ndarray,
        album: np.ndarray,
    ) -> None:
        self.uniq, g = np.unique(codes, return_inverse=True)
        self.artist, self.album = np.asarray(artist), np.asarray(album)
        self.a_base = int(self.artist.max(initial=0)) + 2
        self.b_base = int(self.album.max(initial=0)) + 2
        n = np.bincount(g)
        mean = np.bincount(g, weights=score) / n
        std = np.sqrt(np.maximum(np.bincount(g, weights=score * score) / n - mean**2, 0.0)) + EPS
        at50 = np.full(len(n), np.nan)
        hit = rank == (np.minimum(n, N_RECOMMENDATIONS) - 1)[g]
        at50[g[hit]] = score[hit]
        best = np.full(len(n), -np.inf)
        np.maximum.at(best, g, score)
        self.mean, self.std, self.at50, self.best = mean, std, at50, best
        self.g, self.rank, self.score = g, rank, score
        self.in50 = rank < N_RECOMMENDATIONS
        self.a_keys = _keys(g, self.artist[item], self.a_base, 0)
        self.b_keys = _keys(g, self.album[item], self.b_base, 0)

    def _gaps(self, frame: pd.DataFrame, g: np.ndarray, score: np.ndarray) -> None:
        frame["s1_z"] = ((score - self.mean[g]) / self.std[g]).astype(np.float32)
        frame["s1_gap50"] = ((score - self.at50[g]) / self.std[g]).astype(np.float32)
        frame["s1_gap_top"] = ((self.best[g] - score) / self.std[g]).astype(np.float32)

    def fill_top(self, top: pd.DataFrame) -> None:
        """Context columns of the top rows themselves (``top`` rows in the order given to the constructor)."""
        self._gaps(top, self.g, self.score)
        in50 = self.in50.astype(np.float32)
        top["art_in_top50"] = _count_in(self.a_keys, self.a_keys[self.in50]) - in50
        top["alb_in_top50"] = _count_in(self.b_keys, self.b_keys[self.in50]) - in50
        top["art_in_topk"] = _count_in(self.a_keys, self.a_keys) - 1
        order = np.lexsort((self.rank, self.a_keys))
        art_order = np.empty(len(top), np.float32)
        art_order[order] = positions_in_runs(self.a_keys[order])
        top["art_order"] = art_order

    def fill_low(self, low: pd.DataFrame, codes: np.ndarray, score: np.ndarray, item: np.ndarray) -> None:
        """The same columns for rows below the top (their playlists must have top rows)."""
        g = np.searchsorted(self.uniq, codes)
        self._gaps(low, g, score)
        a_keys = _keys(g, self.artist[item], self.a_base, len(self.g))
        b_keys = _keys(g, self.album[item], self.b_base, len(self.g))
        low["art_in_top50"] = _count_in(a_keys, self.a_keys[self.in50])
        low["alb_in_top50"] = _count_in(b_keys, self.b_keys[self.in50])
        low["art_in_topk"] = _count_in(a_keys, self.a_keys)
        low["art_order"] = low["art_in_topk"].to_numpy()  # after every same-artist top row


def _keys(g: np.ndarray, codes: np.ndarray, base: int, offset: int) -> np.ndarray:
    """(group, artist/album) keys; missing codes (< 0) get unique negative keys so they never match."""
    keys = g.astype(np.int64) * base + codes.astype(np.int64) + 1
    missing = codes < 0
    keys[missing] = -1 - offset - np.flatnonzero(missing)
    return keys


def _count_in(keys: np.ndarray, pool_keys: np.ndarray) -> np.ndarray:
    uniq, cnt = np.unique(pool_keys, return_counts=True)
    if len(uniq) == 0:
        return np.zeros(len(keys), np.float32)
    pos = np.clip(np.searchsorted(uniq, keys), 0, len(uniq) - 1)
    return np.where(uniq[pos] == keys, cnt[pos], 0).astype(np.float32)


def apc_eval(n_hidden: np.ndarray) -> Callable:
    """LightGBM custom metric: the exact challenge score (harmonic mean of mean NDCG@50 and mean Recall@50).

    ``n_hidden`` holds ``|hidden|`` per group, in the order of the evaluation groups; hidden tracks missing
    from a group still count in the recall denominator and in IDCG, as in :mod:`evaluation.metrics`.
    """
    n_hidden = np.maximum(np.asarray(n_hidden, np.int64), 1)

    def metric(y_true, y_pred, weight, group):
        sizes = np.asarray(group, np.int64)
        if len(sizes) != len(n_hidden):
            raise ValueError(f"apc_eval: {len(sizes)} groups, {len(n_hidden)} hidden counts")
        codes = np.repeat(np.arange(len(sizes)), sizes)
        return "apc", apc_score(codes, np.asarray(y_true), np.asarray(y_pred), n_hidden), True

    return metric


def apc_score(codes: np.ndarray, labels: np.ndarray, scores: np.ndarray, n_hidden: np.ndarray) -> float:
    """Challenge score of rows grouped by dense ``codes`` (0..G-1), ``n_hidden`` per code."""
    order = np.lexsort((-np.asarray(scores, np.float64), codes))
    sorted_codes = codes[order]
    pos = positions_in_runs(sorted_codes)
    top = pos < N_RECOMMENDATIONS
    lab = np.asarray(labels)[order][top].astype(np.float64)
    groups = len(n_hidden)
    dcg = np.bincount(sorted_codes[top], weights=lab * DISCOUNT[pos[top]], minlength=groups)
    hits = np.bincount(sorted_codes[top], weights=lab, minlength=groups)
    n_hidden = np.maximum(np.asarray(n_hidden, np.int64), 1)
    ndcg = dcg / IDCG[np.minimum(n_hidden, N_RECOMMENDATIONS)]
    return harmonic_mean(float(ndcg.mean()), float((hits / n_hidden).mean()))


def _stage2_settings(r: RankingSettings) -> tuple[RankingSettings, dict]:
    zr = replace(
        r,
        lgbm_objective="lambdarank",
        lgbm_n_estimators=r.s2_n_estimators,
        lgbm_learning_rate=r.s2_learning_rate,
        lgbm_num_leaves=r.s2_num_leaves,
        lgbm_min_child_samples=r.s2_min_child_samples,
        lgbm_subsample=r.s2_subsample,
        lgbm_colsample=r.s2_colsample,
        lgbm_truncation_level=r.s2_truncation,
        early_stopping_rounds=r.s2_early_stopping,
    )
    return zr, {"reg_lambda": r.s2_lambda_l2}


def _grouped(frame: pd.DataFrame) -> pd.DataFrame:
    """Rows of each playlist contiguous (stable: keeps the stage-1 order inside a playlist)."""
    codes = pd.factorize(frame[PLAYLIST_ID].to_numpy())[0]
    return frame.iloc[np.argsort(codes, kind="stable")].reset_index(drop=True)


def predict_stage2(models: list, frame: pd.DataFrame, features: list[str]) -> np.ndarray:
    """Rank average (within playlist) of every model's scores, higher = better."""
    codes = pd.factorize(frame[PLAYLIST_ID].to_numpy())[0]
    total = np.zeros(len(frame), np.float64)
    for m in models:
        total += within_group_rank(codes, lgbm.predict(m, frame, features))
    return (-total / max(len(models), 1)).astype(np.float32)


def combined_score(top: pd.DataFrame, pred: np.ndarray, alpha: float, k: int) -> np.ndarray:
    """alpha * stage-1 order + (1 - alpha) * stage-2 order inside the top ``k`` (both as ``1 - rank / k``)."""
    codes = pd.factorize(top[PLAYLIST_ID].to_numpy())[0]
    rank2 = within_group_rank(codes, pred)
    rank1 = top["s1_rank"].to_numpy()
    return (alpha * (1.0 - rank1 / k) + (1.0 - alpha) * (1.0 - rank2 / k)).astype(np.float64)


def merge_stage2(
    frame: pd.DataFrame, rank1: np.ndarray, top_idx: np.ndarray, combined: np.ndarray, k: int
) -> None:
    """Write ``p_s2`` on every row: top ``k`` by ``combined`` (``k+1 .. 2k``), the rest in stage-1 order.

    ``combined`` is aligned with ``top_idx`` (rows grouped, stage-1 order); ties keep the stage-1 order.
    """
    out = (k - rank1).astype(np.float64)
    codes = pd.factorize(frame[PLAYLIST_ID].to_numpy()[top_idx])[0]
    out[top_idx] = 2 * k - within_group_rank(codes, combined)
    frame[S2_COLUMN] = out.astype(np.float32)


def _score_rows(frame: pd.DataFrame, column: str, ids: np.ndarray, n_hidden: pd.Series) -> float:
    codes = pd.Index(ids).get_indexer(frame[PLAYLIST_ID].to_numpy())
    if (codes < 0).any():
        raise ValueError("rows of playlists outside ids")
    return apc_score(codes, frame[LABEL].to_numpy(), frame[column].to_numpy(), n_hidden.loc[ids].to_numpy())


def choose_alpha(
    tops: pd.DataFrame,
    pred: np.ndarray,
    alphas: list[float],
    k: int,
    ids: np.ndarray,
    n_hidden: pd.Series,
) -> tuple[float, dict[float, float]]:
    """Best ``alpha`` on out-of-fold Val-A rows (``alpha = 1`` = stage 1 only, always a candidate); ties go to
    the larger alpha (closer to stage 1)."""
    scores = {}
    tmp = tops[[PLAYLIST_ID, LABEL]].copy()
    for a in sorted({*map(float, alphas), 1.0}, reverse=True):
        tmp["_c"] = combined_score(tops, pred, a, k)
        scores[a] = _score_rows(tmp, "_c", ids, n_hidden)
    best = max(scores, key=lambda a: (scores[a], a))
    return best, scores


@dataclass
class Stage2Fit:
    """Fitted stage 2: fold models, the stage-1 column, ``alpha`` and the out-of-fold Val-A summary."""

    models: list
    column: str
    model_cols: list[str]
    features: list[str]
    alpha: float
    k: int
    best_iterations: list
    oof: dict[float, float]
    summary: str

    def apply(self, frame: pd.DataFrame, artist: np.ndarray, album: np.ndarray) -> None:
        """Add ``p_s2`` to a scored frame (Val-B or test) with the average of all fold models."""
        rows = stage2_rows(frame, self.column, self.k, self.model_cols, artist, album)
        pred = predict_stage2(self.models, rows.top, self.features)
        combined = combined_score(rows.top, pred, self.alpha, self.k)
        merge_stage2(frame, rows.rank1, rows.top_idx, combined, self.k)
        score = frame[self.column].to_numpy()
        lead, cut = rows.rank1 == 0, rows.rank1 == N_RECOMMENDATIONS - 1
        log.info(
            "stage 2 applied to %s playlists: mean %s at rank 1 %.4f, at rank 50 %.4f (drift check)",
            f"{int(lead.sum()):,}",
            self.column,
            float(score[lead].mean()) if lead.any() else float("nan"),
            float(score[cut].mean()) if cut.any() else float("nan"),
        )


def fit_stage2(
    r: RankingSettings,
    seed: int,
    halves: tuple[pd.DataFrame, pd.DataFrame],
    features: list[str],
    n_hidden: pd.Series,
    val_b_ids: set,
    artist: np.ndarray,
    album: np.ndarray,
) -> Stage2Fit:
    """Cross-fit stage 2 on the two scored Val-A halves; adds out-of-fold ``p_s2`` to both halves in place.

    ``n_hidden``: ``|hidden|`` indexed by playlist id (validation playlists).
    """
    start = time.perf_counter()
    k = r.s2_k
    column = base_column(r, halves[1])
    model_cols = model_columns(halves[1])
    feats = stage2_features(features, model_cols)
    rows = [
        stage2_rows(h, column, k, model_cols, artist, album, r.s2_low_neg, seed + 7 + i)
        for i, h in enumerate(halves)
    ]
    ids = [pd.unique(h[PLAYLIST_ID].to_numpy()) for h in halves]
    if set(ids[0]) & set(ids[1]) or (set(ids[0]) | set(ids[1])) & set(val_b_ids):
        raise ValueError("stage 2: the Val-A halves overlap each other or Val-B")
    zr, params = _stage2_settings(r)
    models, best, oof = [], [], [None, None]
    for f in (0, 1):
        parts = [rows[f].top] + ([rows[f].low] if rows[f].low is not None else [])
        train = _grouped(pd.concat(parts, ignore_index=True))
        stop = rows[1 - f].top
        metric = apc_eval(n_hidden.loc[pd.unique(stop[PLAYLIST_ID].to_numpy())].to_numpy())
        fold = [
            lgbm.train_lgbm(train, stop, feats, zr, seed + 2000 + 10 * f + b, metric, params)
            for b in range(max(r.s2_bag, 1))
        ]
        best += [m.best_iteration_ for m in fold]
        oof[1 - f] = predict_stage2(fold, stop, feats)
        models += fold
        del train
    tops = pd.concat([rows[0].top, rows[1].top], ignore_index=True)
    pred = np.concatenate(oof)
    a_ids = np.concatenate(ids)
    alpha, scores = choose_alpha(tops, pred, r.s2_alphas, k, a_ids, n_hidden)
    for h, part, p in zip(halves, rows, oof, strict=True):
        merge_stage2(h, part.rank1, part.top_idx, combined_score(part.top, p, alpha, k), k)
    hits_k = tops.groupby(PLAYLIST_ID, sort=False)[LABEL].sum()
    r_k = float((hits_k.reindex(a_ids, fill_value=0).to_numpy() / n_hidden.loc[a_ids].to_numpy()).mean())
    summary = (
        f"stage 2: K={k}, base={column}, alpha={alpha}, best iterations={best}, "
        f"out-of-fold Val-A score base={scores[1.0]:.4f} stage 2={scores[alpha]:.4f} "
        f"(delta {scores[alpha] - scores[1.0]:+.4f}); alphas "
        + ", ".join(f"{a}: {v:.4f}" for a, v in sorted(scores.items()))
        + f"; Val-A Recall@{k} of the base (bound) {r_k:.4f}; {time.perf_counter() - start:.0f}s"
    )
    log.info("%s", summary)
    return Stage2Fit(models, column, model_cols, feats, alpha, k, best, scores, summary)
