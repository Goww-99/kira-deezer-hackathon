"""Ranker steps shared by levels 3-5 and ``tune --level 3|5``: train, score, compare, per-scenario choice.

* ``ranking.lgbm_bag`` LightGBM models (seeds ``seed, seed + 1, ...``) are averaged into ``p_lgbm``.
* CatBoost (``ranking.use_catboost``) gives ``p_cat``; ``p_avg`` is the rank average of both.
* ``ranking.catboost_bag`` CatBoost models (seeds) are averaged into ``p_cat``.
* ``ranking.zoo``: extra ranker variants (``ranking.*`` overrides, e.g. ``{catboost_loss: QuerySoftMax}``),
  each scored as ``p_zoo<i>`` (label ``zoo<i>``); only the model kinds an entry changes are trained
  (CatBoost for
  ``catboost_*`` keys, LightGBM for ``lgbm_*`` keys, both otherwise). With a zoo, ``p_all`` ("all models") is
  the rank average of LightGBM, CatBoost and every zoo column.
* ``ranking.per_scenario``: for each scenario the best of {blend, LightGBM, CatBoost, average, zoo, all} is
  chosen on held-out **Val-A** playlists the rankers were not trained on, and applied as ``p_mix``
  ("per-scenario
  choice"), e.g. the blend for ``title_only`` where the ranker has little to work with. Val-B stays an honest
  measurement because it is not used to choose.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace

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
S2_LABEL, S2_COLUMN = "stage 2", "p_s2"
COLUMNS = {**LABELS, S2_LABEL: S2_COLUMN, MIX_LABEL: MIX_COLUMN}
ALL_LABEL, ALL_COLUMN = "all models", "p_all"
ZOO_LABEL, ZOO_COLUMN = "zoo", "p_zoo"
CAT_BAG_SEED_STEP = 101  # seeds of the extra CatBoost models: seed + k * step


@dataclass
class Models:
    """Trained rankers: a bag of LightGBM models, optional CatBoost models (first + bag) and zoo variants."""

    lgbm: list
    cat: object | None
    cat_more: list = field(default_factory=list)
    zoo: list = field(default_factory=list)  # [(description, Models)]


def column_of(label: str) -> str:
    """Score column of a report label (``zoo<i>`` -> ``p_zoo<i>``, ``all models`` -> ``p_all``)."""
    if label in COLUMNS:
        return COLUMNS[label]
    if label == ALL_LABEL:
        return ALL_COLUMN
    if label.startswith(ZOO_LABEL) and label[len(ZOO_LABEL) :].isdigit():
        return ZOO_COLUMN + label[len(ZOO_LABEL) :]
    raise KeyError(f"unknown ranker label {label!r}")


def zoo_description(overrides: dict) -> str:
    """``key=value, ...`` of one zoo entry."""
    return ", ".join(f"{k}={v}" for k, v in overrides.items())


def train_models(
    settings: Settings, train: pd.DataFrame, stop: pd.DataFrame, features: list[str], cat=None
) -> Models:
    """Train the LightGBM bag, CatBoost (``catboost_bag`` seeds) and every ``ranking.zoo`` variant.

    A given ``cat`` replaces the first CatBoost model (reuse across tuning variants).
    """
    r = settings.ranking
    bag = [lgbm.train_lgbm(train, stop, features, r, settings.seed + i) for i in range(max(r.lgbm_bag, 1))]
    more: list = []
    if r.use_catboost:
        if cat is None:
            cat = catboost_ranker.train_catboost(train, stop, features, r, settings.seed)
        if cat is not None:
            more = [
                catboost_ranker.train_catboost(
                    train, stop, features, r, settings.seed + k * CAT_BAG_SEED_STEP
                )
                for k in range(1, max(r.catboost_bag, 1))
            ]
    zoo = []
    for i, overrides in enumerate(r.zoo):
        zr = replace(r, **overrides, zoo=[], lgbm_bag=1, catboost_bag=1)
        keys = set(overrides)
        seed = settings.seed + 1000 + i
        if all(k.startswith("catboost_") for k in keys):
            if not r.use_catboost:
                log.warning("zoo%d (%s): CatBoost is off, skipped", i, zoo_description(overrides))
                continue
            entry = Models([], catboost_ranker.train_catboost(train, stop, features, zr, seed))
        elif all(k.startswith("lgbm_") for k in keys):
            entry = Models([lgbm.train_lgbm(train, stop, features, zr, seed)], None)
        else:
            z_cat = (
                catboost_ranker.train_catboost(train, stop, features, zr, seed) if zr.use_catboost else None
            )
            entry = Models([lgbm.train_lgbm(train, stop, features, zr, seed)], z_cat)
        zoo.append((zoo_description(overrides), entry))
    return Models(bag, cat if r.use_catboost else None, more if r.use_catboost else [], zoo)


def _mean_prediction(models: Models, frame: pd.DataFrame, features: list[str]) -> dict[str, np.ndarray]:
    out = {}
    if models.lgbm:
        out["lgbm"] = np.mean([lgbm.predict(m, frame, features) for m in models.lgbm], axis=0).astype(
            np.float32
        )
    cats = [m for m in [models.cat, *models.cat_more] if m is not None]
    if cats:
        out["cat"] = np.mean([catboost_ranker.predict(m, frame, features) for m in cats], axis=0).astype(
            np.float32
        )
    return out


def score(frame: pd.DataFrame, models: Models, features: list[str]) -> None:
    """Add ``p_lgbm`` (bag mean), with CatBoost ``p_cat`` (bag mean) and ``p_avg`` (rank average), every zoo
    column ``p_zoo<i>`` and, with a zoo, ``p_all`` (rank average of all), in place."""
    main = _mean_prediction(models, frame, features)
    frame["p_lgbm"] = main["lgbm"]
    if "cat" in main:
        frame["p_cat"] = main["cat"]
        frame["p_avg"] = rank_average(frame, ["p_lgbm", "p_cat"])
    zoo_columns = []
    for i, (_, entry) in enumerate(models.zoo):
        parts = _mean_prediction(entry, frame, features)
        column = f"{ZOO_COLUMN}{i}"
        if len(parts) == 1:
            frame[column] = next(iter(parts.values()))
        else:
            tmp = [f"_{column}_{k}" for k in parts]
            for name, values in zip(tmp, parts.values(), strict=True):
                frame[name] = values
            frame[column] = rank_average(frame, tmp)
            for name in tmp:
                del frame[name]
        zoo_columns.append(column)
    if zoo_columns:
        frame[ALL_COLUMN] = rank_average(frame, [c for c in ("p_lgbm", "p_cat") if c in frame] + zoo_columns)


def _label_columns(rows: pd.DataFrame) -> dict[str, str]:
    """Labels present in ``rows``: base labels, zoo, all models, then the per-scenario choice (last)."""
    out = {label: column for label, column in LABELS.items() if column in rows}
    zoo = sorted(
        int(c[len(ZOO_COLUMN) :])
        for c in rows.columns
        if c.startswith(ZOO_COLUMN) and c[len(ZOO_COLUMN) :].isdigit()
    )
    out.update({f"{ZOO_LABEL}{i}": f"{ZOO_COLUMN}{i}" for i in zoo})
    if ALL_COLUMN in rows:
        out[ALL_LABEL] = ALL_COLUMN
    if S2_COLUMN in rows:
        out[S2_LABEL] = S2_COLUMN
    if MIX_COLUMN in rows:
        out[MIX_LABEL] = MIX_COLUMN
    return out


def reports_by_label(
    rows: pd.DataFrame, split: ValidationSplit, fallback: np.ndarray
) -> dict[str, ScoreReport]:
    """Val report of every score column present in ``rows`` (rows of the playlists of ``split`` only)."""
    out = {}
    for label, column in _label_columns(rows).items():
        top = top_items(rows, column, split.queries.ids, N_RECOMMENDATIONS)
        out[label] = evaluate_predictions(fill_predictions(top, split.queries, fallback), split)
    return out


def scenario_choice(reports: dict[str, ScoreReport], fixed: dict[str, str] | None = None) -> dict[str, str]:
    """Best label per scenario (``"default"`` = best overall, used for scenarios not seen, e.g. controls).

    ``fixed`` (``ranking.fixed_choice``) pins a label for some scenarios when that label was scored, e.g.
    ``{title_only: blend}``: with ~250 title_only playlists in the choice half, the pick there is noisy.
    """
    candidates = {k: v for k, v in reports.items() if k != MIX_LABEL}
    choice = {"default": max(candidates, key=lambda k: candidates[k].score)}
    scenarios = set().union(*(set(v.per_scenario.index) for v in candidates.values()))
    for scen in scenarios:
        choice[scen] = max(candidates, key=lambda k: candidates[k].per_scenario["score"].get(scen, -1.0))
    for scen, label in (fixed or {}).items():
        if label in candidates:
            choice[scen] = label
    return choice


def add_mix(frame: pd.DataFrame, choice: dict[str, str]) -> None:
    """``p_mix`` = the chosen label's score column, per row according to the row's scenario."""
    scen = frame[SCENARIO].astype(str).to_numpy()
    out = np.zeros(len(frame), np.float32)
    for s in np.unique(scen):
        rows = scen == s
        out[rows] = frame[column_of(choice.get(s, choice["default"]))].to_numpy()[rows]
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
    reports, choice, _ = assess_rows(settings, frame, split, holdout_ids, models, features, fallback)
    return reports, choice


def assess_rows(
    settings: Settings,
    frame: pd.DataFrame,
    split: ValidationSplit,
    holdout_ids: set,
    models: Models,
    features: list[str],
    fallback: np.ndarray,
) -> tuple[dict[str, ScoreReport], dict[str, str] | None, pd.DataFrame]:
    """:func:`assess`, also returning the scored Val-B rows (score columns of every label)."""
    b_mask = split.parts == "B"
    val_b = split.select(b_mask)
    b_rows = frame[frame[PLAYLIST_ID].isin(set(val_b.queries.ids)).to_numpy()].copy()
    score(b_rows, models, features)
    h_rows = None
    if settings.ranking.per_scenario and holdout_ids:
        h_rows = frame[frame[PLAYLIST_ID].isin(holdout_ids).to_numpy()].copy()
        score(h_rows, models, features)
    reports, choice = assess_scored(settings, h_rows, b_rows, split, holdout_ids, fallback)
    return reports, choice, b_rows


def assess_scored(
    settings: Settings,
    h_rows: pd.DataFrame | None,
    b_rows: pd.DataFrame,
    split: ValidationSplit,
    holdout_ids: set,
    fallback: np.ndarray,
) -> tuple[dict[str, ScoreReport], dict[str, str] | None]:
    """Val-B reports of already scored rows; with ``ranking.per_scenario`` (and ``h_rows``) the per-scenario
    choice is made on the hold-out rows and added to ``b_rows`` as ``p_mix``."""
    val_b = split.select(split.parts == "B")
    choice = None
    if settings.ranking.per_scenario and holdout_ids and h_rows is not None:
        hold = split.select(pd.Index(split.queries.ids).isin(holdout_ids))
        choice = scenario_choice(reports_by_label(h_rows, hold, fallback), settings.ranking.fixed_choice)
        add_mix(b_rows, choice)
        log.info("per-scenario choice (on %s held-out Val-A playlists): %s", f"{len(hold):,}", choice)
    return reports_by_label(b_rows, val_b, fallback), choice


def apply_choice(frame: pd.DataFrame, label: str, choice: dict[str, str] | None) -> str:
    """Score column to rank test candidates with for the chosen label (adds ``p_mix`` when needed)."""
    if label == MIX_LABEL and choice is not None:
        add_mix(frame, choice)
    return column_of(label)
