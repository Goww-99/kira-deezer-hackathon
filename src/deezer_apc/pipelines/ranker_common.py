"""Ranker steps shared by levels 3-5 and ``tune --level 3|5``: train, score, compare, per-scenario choice.

* ``ranking.lgbm_bag`` LightGBM models (seeds ``seed, seed + 1, ...``) are averaged into ``p_lgbm``.
* CatBoost (``ranking.use_catboost``) gives ``p_cat``; ``p_avg`` is the rank average of both.
* ``ranking.per_scenario``: for each scenario the best of {blend, LightGBM, CatBoost, average} is chosen on
  held-out **Val-A** playlists the rankers were not trained on, and applied as ``p_mix`` ("per-scenario
  choice"), e.g. the blend for ``title_only`` where the ranker has little to work with. Val-B stays an honest
  measurement because it is not used to choose.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from deezer_apc.candidates.blend import top_items
from deezer_apc.config import Settings
from deezer_apc.domain.types import BLEND, N_RECOMMENDATIONS, PLAYLIST_ID, SCENARIO, ValidationSplit
from deezer_apc.evaluation.metrics import ScoreReport, evaluate_predictions
from deezer_apc.logging_utils import get_logger
from deezer_apc.ranking import catboost_ranker, lgbm
from deezer_apc.ranking.ensemble import rank_average
from deezer_apc.submission.writer import fill_predictions

log = get_logger(__name__)
LABELS = {"blend": BLEND, "LightGBM": "p_lgbm", "CatBoost": "p_cat", "LightGBM + CatBoost": "p_avg"}
MIX_LABEL, MIX_COLUMN = "per-scenario choice", "p_mix"
COLUMNS = {**LABELS, MIX_LABEL: MIX_COLUMN}


@dataclass
class Models:
    """Trained rankers: a bag of LightGBM models and an optional CatBoost model."""

    lgbm: list
    cat: object | None


def train_models(
    settings: Settings, train: pd.DataFrame, stop: pd.DataFrame, features: list[str], cat=None
) -> Models:
    """Train ``ranking.lgbm_bag`` LightGBM models (+ CatBoost unless an already trained ``cat`` is given)."""
    r = settings.ranking
    bag = [lgbm.train_lgbm(train, stop, features, r, settings.seed + i) for i in range(max(r.lgbm_bag, 1))]
    if cat is None and r.use_catboost:
        cat = catboost_ranker.train_catboost(train, stop, features, r, settings.seed)
    return Models(bag, cat if r.use_catboost else None)


def score(frame: pd.DataFrame, models: Models, features: list[str]) -> None:
    """Add ``p_lgbm`` (bag mean), and with CatBoost ``p_cat`` and ``p_avg`` (rank average), in place."""
    frame["p_lgbm"] = np.mean([lgbm.predict(m, frame, features) for m in models.lgbm], axis=0).astype(
        np.float32
    )
    if models.cat is not None:
        frame["p_cat"] = catboost_ranker.predict(models.cat, frame, features)
        frame["p_avg"] = rank_average(frame, ["p_lgbm", "p_cat"])


def reports_by_label(
    rows: pd.DataFrame, split: ValidationSplit, fallback: np.ndarray
) -> dict[str, ScoreReport]:
    """Val report of every score column present in ``rows`` (rows of the playlists of ``split`` only)."""
    out = {}
    for label, column in COLUMNS.items():
        if column in rows:
            top = top_items(rows, column, split.queries.ids, N_RECOMMENDATIONS)
            out[label] = evaluate_predictions(fill_predictions(top, split.queries, fallback), split)
    return out


def scenario_choice(reports: dict[str, ScoreReport]) -> dict[str, str]:
    """Best label per scenario (``"default"`` = best overall, used for scenarios not seen, e.g. controls)."""
    candidates = {k: v for k, v in reports.items() if k != MIX_LABEL}
    choice = {"default": max(candidates, key=lambda k: candidates[k].score)}
    scenarios = set().union(*(set(v.per_scenario.index) for v in candidates.values()))
    for scen in scenarios:
        choice[scen] = max(candidates, key=lambda k: candidates[k].per_scenario["score"].get(scen, -1.0))
    return choice


def add_mix(frame: pd.DataFrame, choice: dict[str, str]) -> None:
    """``p_mix`` = the chosen label's score column, per row according to the row's scenario."""
    scen = frame[SCENARIO].astype(str).to_numpy()
    out = np.zeros(len(frame), np.float32)
    for s in np.unique(scen):
        rows = scen == s
        out[rows] = frame[COLUMNS[choice.get(s, choice["default"])]].to_numpy()[rows]
    frame[MIX_COLUMN] = out


def assess(
    settings: Settings,
    frame: pd.DataFrame,
    split: ValidationSplit,
    holdout_ids: set,
    models: Models,
    features: list[str],
    fallback: np.ndarray,
) -> tuple[dict[str, ScoreReport], dict[str, str] | None]:
    """Score the hold-out (Val-A, not trained on) and Val-B rows; returns ``(Val-B reports, choice)``.

    With ``ranking.per_scenario`` the per-scenario choice is made on the hold-out playlists and added to the
    Val-B reports as "per-scenario choice".
    """
    b_mask = split.parts == "B"
    val_b = split.select(b_mask)
    b_rows = frame[frame[PLAYLIST_ID].isin(set(val_b.queries.ids)).to_numpy()].copy()
    score(b_rows, models, features)
    choice = None
    if settings.ranking.per_scenario and holdout_ids:
        hold = split.select(pd.Index(split.queries.ids).isin(holdout_ids))
        h_rows = frame[frame[PLAYLIST_ID].isin(holdout_ids).to_numpy()].copy()
        score(h_rows, models, features)
        choice = scenario_choice(reports_by_label(h_rows, hold, fallback))
        add_mix(b_rows, choice)
        log.info("per-scenario choice (on %s held-out Val-A playlists): %s", f"{len(hold):,}", choice)
    return reports_by_label(b_rows, val_b, fallback), choice


def apply_choice(frame: pd.DataFrame, label: str, choice: dict[str, str] | None) -> str:
    """Score column to rank test candidates with for the chosen label (adds ``p_mix`` when needed)."""
    if label == MIX_LABEL and choice is not None:
        add_mix(frame, choice)
    return COLUMNS[label]
