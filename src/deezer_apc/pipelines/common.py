"""Steps shared by every level: the frozen validation split, training sets without leakage, fill order."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass

import numpy as np
import pandas as pd

from deezer_apc.candidates.context import Context
from deezer_apc.config import Settings
from deezer_apc.data import cache
from deezer_apc.data.catalog import Catalog
from deezer_apc.data.dataset import Dataset
from deezer_apc.domain.types import Playlists, ValidationSplit
from deezer_apc.logging_utils import get_logger
from deezer_apc.validation.split import build_split, split_table, train_fingerprint

log = get_logger(__name__)


class SplitMismatchError(RuntimeError):
    """The frozen split does not match the current training set or validation settings."""


@dataclass(frozen=True)
class FrozenSplit:
    """A validation split with its identifier (recorded in the experiment log)."""

    split: ValidationSplit
    split_id: str
    created: bool


def get_split(settings: Settings, dataset: Dataset, rebuild: bool = False) -> FrozenSplit:
    """Load the frozen split of this profile, or build and freeze it if none exists.

    Raises:
        SplitMismatchError: if the saved split was built from a different training set or with different
            ``validation`` settings. Rebuilding changes every score: agree with the team, then
            ``build-split --rebuild`` and re-run all levels.
    """
    folder = settings.cache_dir / cache.SPLIT_DIR
    fingerprint = train_fingerprint(dataset.train)
    expected = {"n_val": settings.validation.n_val, "seed": settings.validation.seed, "train": fingerprint}
    loaded = None if rebuild else cache.load_split(folder)
    if loaded is not None:
        split, manifest = loaded
        found = {k: manifest.get(k) for k in expected}
        if found != expected:
            raise SplitMismatchError(
                f"frozen split in {folder} was built with {found}, current settings/data give {expected}. "
                "Do not rebuild without agreement; if agreed: build-split --rebuild, then re-run all levels."
            )
        return FrozenSplit(split, manifest["split_id"], created=False)
    split = build_split(dataset.train, settings.validation)
    split_id = hashlib.md5("\n".join(split.queries.ids).encode("utf-8")).hexdigest()[:10]
    cache.save_split(folder, split, {**expected, "split_id": split_id, "table": split_table(split)})
    log.info("validation split %s frozen in %s", split_id, folder)
    return FrozenSplit(split, split_id, created=True)


def training_without(dataset: Dataset, split: ValidationSplit) -> Playlists:
    """Training playlists minus the validation playlists (fit generators on this to score validation)."""
    in_split = pd.Index(dataset.train.ids).isin(split.queries.ids)  # hash lookup (np.isin on str is O(n*m))
    rest = dataset.train.select(~in_split)
    if len(rest) + len(split) != len(dataset.train):
        raise SplitMismatchError("validation playlists are not all in the training set")
    return rest


def fill_order(ctx: Context | np.ndarray, catalog: Catalog) -> np.ndarray:
    """Fallback ranking: tracks by training popularity, then never-seen tracks by metadata popularity.

    Accepts a fitted :class:`Context` or directly the per-track training popularity array.
    """
    pop = ctx.pop if isinstance(ctx, Context) else np.asarray(ctx)
    order = np.argsort(-pop, kind="stable")
    seen = order[pop[order] > 0]
    unseen = np.flatnonzero(pop == 0)
    unseen = unseen[np.argsort(-catalog.popularity_score[unseen], kind="stable")]
    return np.concatenate([seen, unseen])


def format_split_table(frozen: FrozenSplit) -> str:
    """Text table of the split (playlists per scenario and part, mean seeds / hidden)."""
    table = split_table(frozen.split)
    lines = [
        f"validation split {frozen.split_id} ({'new' if frozen.created else 'frozen'}): "
        f"{len(frozen.split):,} playlists",
        f"  {'scenario':<14}{'A':>7}{'B':>7}{'seeds':>8}{'hidden':>9}",
    ]
    for name, row in table.items():
        lines.append(
            f"  {name:<14}{row['A']:>7,}{row['B']:>7,}{row['mean_seeds']:>8.1f}{row['mean_hidden']:>9.1f}"
        )
    return "\n".join(lines)
