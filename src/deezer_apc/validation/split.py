"""Frozen validation split: training playlists cut exactly like the test scenarios.

Procedure (deterministic from ``validation.seed``):

1. Allocate ``n_val`` playlists to the six scenarios in the test proportions (largest remainder).
2. For each scenario, strictest first (``title_25rand`` needs >= 26 tracks), sample playlists that can be
   cut: more known tracks than seeds, and a title when the scenario shows one. Each playlist is used once.
   If a scenario cannot be filled, it gets fewer playlists and a warning is logged (unlike the prototype,
   which silently skipped short playlists and distorted the mix).
3. Cut: seeds = first k tracks (random k positions, kept in playlist order, for ``title_25rand``);
   hidden = all other known tracks. Titles are hidden in ``first5`` / ``first10``.
4. Within each scenario, alternate parts A / B (A = tuning and ranker training, B = measurement).

The split is built once per profile and frozen (saved by :mod:`deezer_apc.data.cache`).
"""

from __future__ import annotations

import hashlib

import numpy as np

from deezer_apc.config import ValidationSettings
from deezer_apc.domain.scenarios import TEST_MIX, ScenarioSpec
from deezer_apc.domain.types import Playlists, ValidationSplit, csr_from_lists
from deezer_apc.logging_utils import get_logger

log = get_logger(__name__)
PARTS = ("A", "B")


def allocate(n_val: int) -> dict[ScenarioSpec, int]:
    """Number of validation playlists per scenario, proportional to the test mix (sums to ``n_val``)."""
    total = sum(s.test_count for s in TEST_MIX)
    exact = np.array([n_val * s.test_count / total for s in TEST_MIX])
    counts = np.floor(exact).astype(int)
    for i in np.argsort(-(exact - counts), kind="stable")[: n_val - counts.sum()]:
        counts[i] += 1
    return {spec: int(c) for spec, c in zip(TEST_MIX, counts, strict=True)}


def train_fingerprint(train: Playlists) -> str:
    """Hash of the training playlist ids the split was built from (detects a changed training set)."""
    digest = hashlib.md5()
    for pid in train.ids:
        digest.update(pid.encode("utf-8") + b"\n")
    return digest.hexdigest()


def build_split(
    train: Playlists, settings: ValidationSettings, exclude: np.ndarray | None = None
) -> ValidationSplit:
    """Cut ``settings.n_val`` training playlists like the test (see module docstring).

    Args:
        train: complete training playlists (internal indices).
        settings: ``n_val`` and ``seed``.
        exclude: optional (n_train,) bool mask of playlists that must not be used (e.g. the validation
            playlists when cutting the extra ranker-training split).

    Returns:
        The split; ``queries.ids`` are training playlist ids, rows grouped by scenario.
    """
    rng = np.random.default_rng(settings.seed)
    available = np.ones(len(train), bool) if exclude is None else ~np.asarray(exclude, bool)
    lengths = train.lengths
    chosen: dict[ScenarioSpec, np.ndarray] = {}
    for spec, target in sorted(allocate(settings.n_val).items(), key=lambda kv: -kv[0].n_seeds):
        eligible = available & (lengths > spec.n_seeds)
        if spec.has_title:
            eligible &= train.has_title
        pool = np.flatnonzero(eligible)
        if len(pool) < target:
            log.warning("%s: only %d eligible playlists for %d requested", spec.scenario, len(pool), target)
        rows = rng.choice(pool, size=min(target, len(pool)), replace=False)
        available[rows] = False
        chosen[spec] = rows
    return _cut(train, [(spec, chosen[spec]) for spec in TEST_MIX], rng)


def _cut(train: Playlists, groups: list[tuple[ScenarioSpec, np.ndarray]], rng: np.random.Generator):
    rows, specs, seeds, hidden, parts = [], [], [], [], []
    for spec, chosen in groups:
        for j, row in enumerate(chosen):
            tracks = train.tracks(int(row))
            if spec.random_seeds:
                pos = np.sort(rng.choice(len(tracks), spec.n_seeds, replace=False))
            else:
                pos = np.arange(spec.n_seeds)
            keep = np.ones(len(tracks), bool)
            keep[pos] = False
            rows.append(row)
            specs.append(spec)
            seeds.append(tracks[pos])
            hidden.append(tracks[keep])
            parts.append(PARTS[j % 2])
    index = np.asarray(rows, np.int64)
    show_title = np.array([s.has_title for s in specs], bool)
    seed_offsets, seed_items = csr_from_lists(seeds)
    hidden_offsets, hidden_items = csr_from_lists(hidden)
    titles_raw = train.titles_raw[index].copy()
    titles_raw[~show_title] = None
    titles = train.titles[index].copy()
    titles[~show_title] = ""
    queries = Playlists(
        ids=train.ids[index],
        titles_raw=titles_raw,
        titles=titles,
        has_title=show_title.copy(),
        offsets=seed_offsets,
        items=seed_items,
        n_raw_tracks=np.array([s.n_seeds for s in specs], np.int32),
        scenarios=np.array([s.scenario for s in specs], dtype=object),
    )
    split = ValidationSplit(queries, hidden_offsets, hidden_items, np.array(parts, dtype=object))
    log.info("validation split: %d playlists, %d hidden tracks", len(split), len(hidden_items))
    return split


def split_table(split: ValidationSplit) -> dict[str, dict[str, float]]:
    """Per scenario: playlists in A / B, mean seeds, mean hidden tracks (for reports)."""
    out: dict[str, dict[str, float]] = {}
    scen = np.array([str(s) for s in split.queries.scenarios])
    for spec in TEST_MIX:
        m = scen == str(spec.scenario)
        out[str(spec.scenario)] = {
            "A": int((m & (split.parts == "A")).sum()),
            "B": int((m & (split.parts == "B")).sum()),
            "mean_seeds": float(split.queries.lengths[m].mean()) if m.any() else 0.0,
            "mean_hidden": float(split.n_hidden[m].mean()) if m.any() else 0.0,
        }
    return out
