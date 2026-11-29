"""CatBoost YetiRank (optional): returns ``None`` when catboost is not installed."""

from __future__ import annotations

import time

import numpy as np
import pandas as pd

from deezer_apc.config import RankingSettings
from deezer_apc.domain.types import LABEL, PLAYLIST_ID
from deezer_apc.logging_utils import get_logger

log = get_logger(__name__)


def train_catboost(
    train: pd.DataFrame, stop: pd.DataFrame, features: list[str], settings: RankingSettings, seed: int
):
    """Fit a ``CatBoostRanker`` (``catboost_loss``), stopped on ``catboost_metric``; None if missing."""
    try:
        from catboost import CatBoostRanker, Pool
    except ImportError:
        log.warning("catboost not installed: skipping (pip install catboost)")
        return None
    start = time.perf_counter()
    model = CatBoostRanker(
        loss_function=settings.catboost_loss,
        eval_metric=settings.catboost_metric,
        iterations=settings.catboost_iterations,
        depth=settings.catboost_depth,
        learning_rate=settings.catboost_learning_rate,
        od_type="Iter",
        od_wait=settings.early_stopping_rounds,
        random_seed=seed,
        verbose=False,
        allow_writing_files=False,
    )
    model.fit(_pool(Pool, train, features), eval_set=_pool(Pool, stop, features), use_best_model=True)
    log.info(
        "CatBoost: %s training rows, best iteration %s (%.0fs)",
        f"{len(train):,}",
        model.get_best_iteration(),
        time.perf_counter() - start,
    )
    return model


def predict(model, frame: pd.DataFrame, features: list[str]) -> np.ndarray:
    """Scores (higher = better) for every row."""
    return np.asarray(model.predict(frame[features]), np.float32)


def _pool(pool_cls, frame: pd.DataFrame, features: list[str]):
    groups = pd.factorize(frame[PLAYLIST_ID].to_numpy())[0]
    return pool_cls(frame[features], frame[LABEL], group_id=groups)
