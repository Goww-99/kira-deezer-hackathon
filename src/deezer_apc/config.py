"""Typed settings loaded from ``configs/*.yaml``.

A preset (e.g. ``configs/mac_m4pro.yaml``) is deep-merged on top of ``base.yaml`` from the same folder,
then command-line overrides (``--set candidates.n_cand=100``) are applied. Unknown keys raise
:class:`ConfigError`, so typos fail loudly. The profile name (used for ``data/cache/<profile>/``) is the
preset file name without extension.

Relative paths (``data.raw_dir``, ``data.cache_dir``, ``output.*``) are anchored at the project root = the
parent of the folder holding the preset (``configs/``), so commands and notebooks work from any directory.
"""

from __future__ import annotations

import copy
import os
from dataclasses import asdict, dataclass, field, fields, is_dataclass, replace
from pathlib import Path
from typing import Any, get_args, get_origin, get_type_hints

import yaml

BASE_CONFIG_NAME = "base.yaml"


class ConfigError(ValueError):
    """Raised when a configuration file or override is invalid."""


@dataclass(frozen=True)
class DataSettings:
    """Where the raw data lives and how much of it to load."""

    raw_dir: str = "data/raw"
    cache_dir: str = "data/cache"
    train_sample: int | None = None
    use_audio: bool = True
    min_playlist_tracks: int = 2
    restrict_catalog: bool = False
    duckdb_memory_limit: str | None = None
    duckdb_threads: int | None = None
    audio_dim: int | None = 128
    audio_fit_rows: int = 200_000
    audio_center: bool = False
    audio_batch_rows: int = 50_000


@dataclass(frozen=True)
class ValidationSettings:
    """Frozen validation split mimicking the test scenarios."""

    n_val: int = 20_000
    seed: int = 42


@dataclass(frozen=True)
class CandidateSettings:
    """Candidate generators and pool construction."""

    n_cand: int = 150
    n_pop_cand: int = 50
    cooc_a: float = 0.5
    cooc_b: float = 2.0
    cooc_c: float = 0.3
    item_knn_beta: float = 0.9
    user_knn_beta: float = 0.6
    knn_max_rows: int = 50_000
    ease_top: int = 20_000
    ease_lambda: float = 500.0
    emb_top: int = 300_000
    title_model: str | None = "paraphrase-multilingual-MiniLM-L12-v2"
    title_k: int = 30
    title_min_sim: float = 0.35
    title_smoothing: float = 5.0
    title_track_cap: int = 1000
    title_sim_power: float = 3.0
    artist_top: int = 50
    emb_recency_min: float = 0.5
    rp3_alpha: float = 1.0
    rp3_beta: float = 0.5
    svd_top: int = 200_000
    svd_factors: int = 128
    svd_iter: int = 4
    artist_cooc_k: int = 30
    artist_cooc_tracks: int = 10
    artist_cooc_self: float = 0.3


def _level1_weights() -> dict[str, dict[str, float]]:
    return {
        "default": {"cooc": 1.0, "title": 0.3, "pop": 0.05},
        "title_only": {"title": 1.0, "pop": 0.1},
        "title_1": {"cooc": 1.0, "title": 0.6, "pop": 0.05},
    }


@dataclass(frozen=True)
class Level1Settings:
    """Level 1 baseline: generators and fixed z-score blend weights per scenario.

    ``weights`` maps a scenario key (or ``"default"``) to ``{generator: weight}``.
    """

    generators: list[str] = field(default_factory=lambda: ["pop", "title", "cooc"])
    weights: dict[str, dict[str, float]] = field(default_factory=_level1_weights)
    tune_weights: bool = False


def _level2_generators() -> list[str]:
    return ["pop", "title", "title_enc", "cooc", "item_knn", "user_knn", "ease", "emb", "audio", "artist"]


def _level2_weights() -> dict[str, dict[str, float]]:
    return {
        "default": {
            "ease": 0.5,
            "item_knn": 0.3,
            "user_knn": 0.3,
            "cooc": 0.2,
            "emb": 0.1,
            "audio": 0.05,
            "title_enc": 0.2,
            "title": 0.1,
            "artist": 0.1,
            "pop": 0.05,
        },
        "title_only": {"title": 0.5, "title_enc": 0.5, "pop": 0.1},
    }


@dataclass(frozen=True)
class Level2Settings:
    """Level 2 ensemble: generators, starting blend weights, weight tuning on Val-A."""

    generators: list[str] = field(default_factory=_level2_generators)
    weights: dict[str, dict[str, float]] = field(default_factory=_level2_weights)
    tune_weights: bool = True
    save_pools: bool = True


def _plus_generators() -> list[str]:
    return _level2_generators() + ["rp3"]


@dataclass(frozen=True)
class PlusSettings:
    """Level 5 ("level 3+"): ranker trained on an extra test-like split, pair features, RP3beta, query seeds.

    ``ranker_playlists`` training playlists (disjoint from validation, seed ``ranker_seed``) are cut like the
    test and used only to train the ranker; their pools are built ``chunk_playlists`` at a time and sampled
    (positives + ``ranking.max_neg`` negatives) immediately to bound memory.
    """

    generators: list[str] = field(default_factory=_plus_generators)
    ranker_playlists: int = 40_000
    ranker_seed: int = 7
    chunk_playlists: int = 5_000
    transductive: bool = True
    pair_max_rows: int = 50_000
    use_catboost: bool = False
    tag: str = ""
    hard_neg: int = 0
    sasrec_features: bool = False
    late_features: bool = False


@dataclass(frozen=True)
class EnsembleSettings:
    """Level 6: rank-average of the level-3 ranker and one or more level-5 rankers (``level5<tag>`` folders).

    ``plus_tags`` lists the level-5 runs to include (``""`` = the default ``level5`` folder);
    ``include_level3``
    adds the level-3 ranker on the level-2 pools; ``grid`` = weights tried per source (chosen on Val-A
    playlists no model was trained or tuned on).
    """

    include_level3: bool = True
    plus_tags: list[str] = field(default_factory=lambda: [""])
    grid: list[float] = field(default_factory=lambda: [0.0, 0.25, 0.5, 0.75, 1.0])
    missing_rank: int = 2000


@dataclass(frozen=True)
class TuningSettings:
    """Greedy blend-weight search (per scenario, on Val-A) and the ``tune`` command's parameter grid.

    ``level1_params`` / ``level2_params`` map a dotted setting (e.g. ``candidates.cooc_c``) to the values
    tried one at a time by ``tune --level 1|2``.
    """

    grid: list[float] = field(default_factory=lambda: [0.0, 0.05, 0.1, 0.2, 0.3, 0.5, 0.8, 1.0])
    rounds: int = 2
    max_playlists: int = 3000
    level1_params: dict[str, list[Any]] = field(default_factory=dict)  # validated by the target setting
    level2_params: dict[str, list[Any]] = field(default_factory=dict)
    level3_params: dict[str, list[Any]] = field(default_factory=dict)
    level4_params: dict[str, list[Any]] = field(default_factory=dict)
    level5_params: dict[str, list[Any]] = field(default_factory=dict)
    max_val_playlists: int | None = None
    retune_weights: bool = False


@dataclass(frozen=True)
class RankingSettings:
    """Learned rankers (level 3+)."""

    max_neg: int = 150
    use_catboost: bool = True
    early_stopping_rounds: int = 100
    stop_fraction: float = 0.2
    lgbm_objective: str = "lambdarank"
    lgbm_n_estimators: int = 2000
    lgbm_learning_rate: float = 0.05
    lgbm_num_leaves: int = 63
    lgbm_min_child_samples: int = 50
    lgbm_subsample: float = 0.8
    lgbm_colsample: float = 0.8
    lgbm_truncation_level: int = 60
    catboost_iterations: int = 1500
    catboost_depth: int = 8
    catboost_learning_rate: float = 0.06
    catboost_loss: str = "YetiRank"
    catboost_metric: str = "NDCG:top=50"
    importance_top: int = 25
    lgbm_bag: int = 1
    catboost_bag: int = 1
    zoo: list[dict] = field(default_factory=list)
    fixed_choice: dict[str, str] = field(default_factory=dict)
    use_hard_neg: bool = False
    per_scenario: bool = False
    # stage 2 (pipelines/stage2.py): a second LightGBM re-orders each playlist's stage-1 top ``s2_k``, trained
    # on the full Val-A pools (cross-fitted halves) and early-stopped on the exact challenge metric
    s2_enable: bool = False
    s2_k: int = 150
    s2_base: str = "auto"  # stage-1 column; auto = p_all, else p_avg, else p_lgbm (fixed rule, never Val-B)
    s2_truncation: int = 60
    s2_num_leaves: int = 31
    s2_min_child_samples: int = 200
    s2_learning_rate: float = 0.03
    s2_n_estimators: int = 3000
    s2_early_stopping: int = 200
    s2_colsample: float = 0.6
    s2_subsample: float = 0.8
    s2_lambda_l2: float = 10.0
    s2_bag: int = 1
    s2_alphas: list[float] = field(default_factory=lambda: [0.0, 0.25, 0.5, 0.75])
    s2_low_neg: int = 20


@dataclass(frozen=True)
class SequenceSettings:
    """SASRec sequence model (level 4)."""

    device: str = "auto"
    dim: int = 128
    layers: int = 2
    heads: int = 2
    dropout: float = 0.2
    max_len: int = 50
    min_count: int = 3
    max_vocab: int = 500_000
    batch_size: int = 256
    epochs: int = 5
    lr: float = 1e-3
    n_neg: int = 2048
    target: str = "future"
    max_hours: float = 3.0
    refit_full: bool = False
    infer_batch: int = 512
    score_chunk_rows: int = 1_000_000


@dataclass(frozen=True)
class StudySettings:
    """``audio-study``: how much the audio projection + int8 re-quantisation keep of the organisers' vectors.

    ``audio_rows`` tracks are sampled among the ``candidates.emb_top`` most played training tracks (the tracks
    audio kNN searches); the first ``queries`` of them are queries; neighbours are compared at ``k``.
    """

    audio_rows: int = 100_000
    queries: int = 1_000
    dims: list[int] = field(default_factory=lambda: [128, 256, 512])
    k: int = 50
    artist_k: int = 10
    query_chunk: int = 250


@dataclass(frozen=True)
class OutputSettings:
    """Where submissions and the experiment log are written."""

    dir: str = "outputs"
    submissions_dir: str = "outputs/submissions"
    experiments_csv: str = "outputs/experiments.csv"
    include_controls: bool = False
    champion_margin: float = 0.001
    export_top: int = 300
    blend_grid: list[float] = field(default_factory=lambda: [0.0, 0.25, 0.5, 0.75, 1.0])


@dataclass(frozen=True)
class Settings:
    """All settings for one run."""

    profile: str = "base"
    seed: int = 42
    data: DataSettings = field(default_factory=DataSettings)
    validation: ValidationSettings = field(default_factory=ValidationSettings)
    candidates: CandidateSettings = field(default_factory=CandidateSettings)
    level1: Level1Settings = field(default_factory=Level1Settings)
    level2: Level2Settings = field(default_factory=Level2Settings)
    tuning: TuningSettings = field(default_factory=TuningSettings)
    plus: PlusSettings = field(default_factory=PlusSettings)
    ensemble: EnsembleSettings = field(default_factory=EnsembleSettings)
    ranking: RankingSettings = field(default_factory=RankingSettings)
    sequence: SequenceSettings = field(default_factory=SequenceSettings)
    study: StudySettings = field(default_factory=StudySettings)
    output: OutputSettings = field(default_factory=OutputSettings)

    @property
    def cache_dir(self) -> Path:
        """Artefact folder for this profile: ``<data.cache_dir>/<profile>``."""
        return Path(self.data.cache_dir) / self.profile

    def to_dict(self) -> dict[str, Any]:
        """Plain nested dict (for logging / saving next to artefacts)."""
        return asdict(self)


def load_settings(path: str | Path, overrides: list[str] | None = None) -> Settings:
    """Load a preset merged over ``base.yaml``, then apply ``key.sub=value`` overrides.

    Args:
        path: preset YAML file (``base.yaml`` itself is allowed).
        overrides: strings like ``"candidates.n_cand=100"``; values are parsed as YAML scalars.

    Returns:
        Validated, immutable :class:`Settings`.
    """
    path = Path(path)
    if not path.exists():
        raise ConfigError(f"config file not found: {path}")
    merged: dict[str, Any] = {}
    base = path.with_name(BASE_CONFIG_NAME)
    if base.exists() and base.resolve() != path.resolve():
        merged = _read_yaml(base)
    merged = _deep_merge(merged, _read_yaml(path))
    for item in overrides or []:
        _apply_override(merged, item)
    merged.setdefault("profile", path.stem)
    return anchor_paths(_build(Settings, merged, ""), Path(os.path.abspath(path)).parent.parent)


def with_overrides(settings: Settings, overrides: list[str]) -> Settings:
    """Copy of ``settings`` with ``key.sub=value`` overrides (same validation as :func:`load_settings`)."""
    tree = settings.to_dict()
    for item in overrides:
        _apply_override(tree, item)
    return _build(Settings, tree, "")


def anchor_paths(settings: Settings, root: Path) -> Settings:
    """Make relative data / output paths absolute, relative to ``root``."""

    def fix(value: str) -> str:
        p = Path(value)
        # normpath, not resolve(): keep symlinked folders (e.g. data/raw -> ../Dataset) under their own name
        return os.path.normpath(p if p.is_absolute() else root / p)

    d, o = settings.data, settings.output
    return replace(
        settings,
        data=replace(d, raw_dir=fix(d.raw_dir), cache_dir=fix(d.cache_dir)),
        output=replace(
            o,
            dir=fix(o.dir),
            submissions_dir=fix(o.submissions_dir),
            experiments_csv=fix(o.experiments_csv),
        ),
    )


def _read_yaml(path: Path) -> dict[str, Any]:
    with open(path, encoding="utf-8") as f:
        content = yaml.safe_load(f) or {}
    if not isinstance(content, dict):
        raise ConfigError(f"{path}: top level must be a mapping")
    return content


def _deep_merge(base: dict[str, Any], extra: dict[str, Any]) -> dict[str, Any]:
    out = copy.deepcopy(base)
    for key, value in extra.items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = _deep_merge(out[key], value)
        else:
            out[key] = copy.deepcopy(value)
    return out


def _apply_override(tree: dict[str, Any], item: str) -> None:
    if "=" not in item:
        raise ConfigError(f"override must look like key.sub=value, got {item!r}")
    dotted, raw = item.split("=", 1)
    keys = dotted.strip().split(".")
    node = tree
    for key in keys[:-1]:
        node = node.setdefault(key, {})
        if not isinstance(node, dict):
            raise ConfigError(f"override {item!r}: {key!r} is not a section")
    node[keys[-1]] = yaml.safe_load(raw)


def _build(cls: type, values: dict[str, Any], where: str) -> Any:
    hints = get_type_hints(cls)
    names = {f.name for f in fields(cls)}
    unknown = set(values) - names
    if unknown:
        raise ConfigError(f"unknown key(s) in {where or 'config'}: {sorted(unknown)}")
    kwargs = {}
    for name, value in values.items():
        hint = hints[name]
        if is_dataclass(hint):
            if not isinstance(value, dict):
                raise ConfigError(f"{where}{name} must be a mapping")
            kwargs[name] = _build(hint, value, f"{where}{name}.")
        else:
            kwargs[name] = _coerce(value, hint, f"{where}{name}")
    return cls(**kwargs)


def _coerce(value: Any, hint: Any, where: str) -> Any:
    """Light type check: ints accepted for floats, None only for optional fields."""
    if hint is Any:
        return value
    origin = get_origin(hint)
    if origin is list:
        if not isinstance(value, list):
            raise ConfigError(f"{where} must be a list, got {value!r}")
        return [_coerce(v, get_args(hint)[0], f"{where}[{i}]") for i, v in enumerate(value)]
    if origin is dict:
        if not isinstance(value, dict):
            raise ConfigError(f"{where} must be a mapping, got {value!r}")
        key_hint, value_hint = get_args(hint)
        return {_coerce(k, key_hint, where): _coerce(v, value_hint, f"{where}.{k}") for k, v in value.items()}
    allowed = getattr(hint, "__args__", (hint,))
    if value is None:
        if type(None) in allowed:
            return None
        raise ConfigError(f"{where} cannot be null")
    if float in allowed and isinstance(value, int) and not isinstance(value, bool):
        return float(value)
    if bool in allowed and not isinstance(value, bool):
        raise ConfigError(f"{where} must be true/false, got {value!r}")
    if int in allowed and isinstance(value, bool):
        raise ConfigError(f"{where} must be an integer, got {value!r}")
    if not isinstance(value, tuple(a for a in allowed if isinstance(a, type))):
        raise ConfigError(f"{where} has wrong type {type(value).__name__}: {value!r}")
    return value
