"""Learned rankers for notebooks 3 and 4: LightGBM LambdaRank, CatBoost YetiRank, rank averaging."""
from __future__ import annotations

import time

import numpy as np
import pandas as pd

from .common import log
from .generators import rank_within


def sample_for_training(frame: pd.DataFrame, max_neg: int, seed: int = 42) -> pd.DataFrame:
    """Keep every positive and up to `max_neg` random negatives per playlist; drop playlists without positives."""
    has_pos = frame.groupby("playlist_id", sort=False)["label"].transform("max") > 0
    f = frame[has_pos]
    neg = f[f["label"] == 0].sample(frac=1.0, random_state=seed)
    neg = neg[neg.groupby("playlist_id").cumcount() < max_neg]
    out = pd.concat([f[f["label"] == 1], neg])
    return out.sort_values("playlist_id", kind="stable").reset_index(drop=True)


def _groups(frame):
    return frame.groupby("playlist_id", sort=False).size().to_numpy()


def train_lgbm(train: pd.DataFrame, valid: pd.DataFrame, feats: list[str], seed: int = 42, **params):
    import lightgbm as lgb
    t0 = time.time()
    p = dict(objective="lambdarank", n_estimators=2000, learning_rate=0.05, num_leaves=63,
             min_child_samples=50, subsample=0.8, subsample_freq=1, colsample_bytree=0.8,
             lambdarank_truncation_level=60, random_state=seed, verbose=-1)
    p.update(params)
    model = lgb.LGBMRanker(**p)
    valid = valid.sort_values("playlist_id", kind="stable")
    model.fit(train[feats], train["label"], group=_groups(train),
              eval_set=[(valid[feats], valid["label"])], eval_group=[_groups(valid)],
              eval_at=[50], callbacks=[lgb.early_stopping(100, verbose=False)])
    log(f"LightGBM: best iteration {model.best_iteration_} ({time.time() - t0:.0f}s)")
    return model


def train_catboost(train: pd.DataFrame, valid: pd.DataFrame, feats: list[str], seed: int = 42, **params):
    """Returns None if catboost is not installed."""
    try:
        from catboost import CatBoostRanker, Pool
    except ImportError:
        log("catboost not installed: skipping (pip install catboost)")
        return None
    t0 = time.time()
    try:
        import torch
        task = "GPU" if torch.cuda.is_available() else "CPU"
    except ImportError:
        task = "CPU"
    valid = valid.sort_values("playlist_id", kind="stable")
    p = dict(loss_function="YetiRank", iterations=2000, learning_rate=0.06, depth=8,
             eval_metric="NDCG:top=50", od_type="Iter", od_wait=100, random_seed=seed,
             task_type=task, verbose=False)
    p.update(params)
    tr = Pool(train[feats], train["label"], group_id=pd.factorize(train["playlist_id"])[0])
    va = Pool(valid[feats], valid["label"], group_id=pd.factorize(valid["playlist_id"])[0])
    model = CatBoostRanker(**p)
    model.fit(tr, eval_set=va, use_best_model=True)
    log(f"CatBoost ({task}): best iteration {model.get_best_iteration()} ({time.time() - t0:.0f}s)")
    return model


def rank_average(frame: pd.DataFrame, cols: list[str], weights=None) -> np.ndarray:
    """Average of within-playlist ranks (lower = better), returned as a score (higher = better)."""
    weights = weights or [1.0] * len(cols)
    tot = np.zeros(len(frame), np.float32)
    for c, w in zip(cols, weights):
        tot += w * rank_within(frame, c)
    return -tot / sum(weights)


def importance(model, feats, top=25) -> pd.Series:
    if hasattr(model, "booster_"):
        imp = pd.Series(model.booster_.feature_importance("gain"), index=feats)
    else:
        imp = pd.Series(model.get_feature_importance(), index=feats)
    return (imp / imp.sum()).sort_values(ascending=False).head(top).round(4)
