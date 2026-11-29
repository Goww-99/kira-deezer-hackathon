"""LightGBM LambdaRank: optimises NDCG@50 directly, early-stopped on held-out playlists."""

from __future__ import annotations

import inspect
import time
from collections.abc import Callable

import numpy as np
import pandas as pd

from deezer_apc.config import RankingSettings
from deezer_apc.domain.types import LABEL
from deezer_apc.logging_utils import get_logger
from deezer_apc.ranking.sampling import group_sizes

log = get_logger(__name__)
EVAL_AT = 50


def train_lgbm(
    train: pd.DataFrame,
    stop: pd.DataFrame,
    features: list[str],
    settings: RankingSettings,
    seed: int,
    eval_metric: Callable | None = None,
    params: dict | None = None,
):
    """Fit an ``LGBMRanker`` on ``train``, early-stopping on ``stop`` (both grouped by playlist).

    ``eval_metric`` (a LightGBM custom metric ``(y, pred, weight, group) -> (name, value, higher_better)``)
    replaces the built-in NDCG@50 for early stopping; ``params`` adds or overrides constructor arguments.

    Returns:
        The fitted model (``best_iteration_`` is used for prediction).
    """
    import lightgbm as lgb

    start = time.perf_counter()
    model = lgb.LGBMRanker(
        objective=settings.lgbm_objective,
        n_estimators=settings.lgbm_n_estimators,
        learning_rate=settings.lgbm_learning_rate,
        num_leaves=settings.lgbm_num_leaves,
        min_child_samples=settings.lgbm_min_child_samples,
        subsample=settings.lgbm_subsample,
        subsample_freq=1,
        colsample_bytree=settings.lgbm_colsample,
        lambdarank_truncation_level=settings.lgbm_truncation_level,
        random_state=seed,
        verbose=-1,
        **({"metric": "None"} if eval_metric is not None else {}),
        **(params or {}),
    )
    if "eval_X" in inspect.signature(model.fit).parameters:  # LightGBM >= 4.7
        evaluation = {"eval_X": (stop[features],), "eval_y": (stop[LABEL],)}
    else:
        evaluation = {"eval_set": [(stop[features], stop[LABEL])]}
    model.fit(
        train[features],
        train[LABEL],
        group=group_sizes(train),
        eval_group=[group_sizes(stop)],
        **({"eval_metric": eval_metric} if eval_metric is not None else {"eval_at": [EVAL_AT]}),
        callbacks=[lgb.early_stopping(settings.early_stopping_rounds, verbose=False)],
        **evaluation,
    )
    log.info(
        "LightGBM: %s training rows, best iteration %s (%.0fs)",
        f"{len(train):,}",
        model.best_iteration_,
        time.perf_counter() - start,
    )
    return model


def predict(model, frame: pd.DataFrame, features: list[str]) -> np.ndarray:
    """Scores (higher = better) for every row."""
    return np.asarray(model.predict(frame[features]), np.float32)


def importance(model, features: list[str], top: int) -> pd.Series:
    """Share of total gain per feature, highest first."""
    gain = pd.Series(model.booster_.feature_importance("gain"), index=features)
    return (gain / max(gain.sum(), 1e-12)).sort_values(ascending=False).head(top)


def model_text(model) -> str:
    """Model as text (save with ``data.cache.save_text``; reload with ``lightgbm.Booster(model_str=...)``)."""
    return model.booster_.model_to_string()
