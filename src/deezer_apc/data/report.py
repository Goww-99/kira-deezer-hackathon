"""Data statistics printed by ``validate-data`` (pure computation on a loaded :class:`Dataset`)."""

from __future__ import annotations

from collections import Counter
from typing import Any

import numpy as np

from deezer_apc.data.dataset import Dataset
from deezer_apc.domain.scenarios import SPEC_BY_SCENARIO, TEST_MIX, Scenario
from deezer_apc.domain.types import Playlists

QUANTILES = (0.0, 0.1, 0.25, 0.5, 0.75, 0.9, 1.0)
TOP_TITLES = 10


def summarise(dataset: Dataset, schema_warnings: list[str] | None = None) -> dict[str, Any]:
    """Nested dict of statistics (JSON-serialisable)."""
    s, train, test, cat = dataset.stats, dataset.train, dataset.test, dataset.catalog
    seen_in_train = np.zeros(cat.n_items, bool)
    seen_in_train[train.items] = True
    return {
        "train": {
            "playlists_in_files": s.n_train_in_files,
            "playlists_selected": s.n_train_selected,
            "playlists_loaded": len(train),
            "dropped_too_short": s.n_train_dropped_short,
            "raw_length": _distribution(train.n_raw_tracks),
            "known_length": _distribution(train.lengths),
            "track_occurrences_in_metadata": _share(
                s.train_track_occurrences_known, s.train_track_occurrences
            ),
            "title_coverage": _share(int(train.has_title.sum()), len(train)),
            "distinct_titles": len(set(train.titles) - {""}),
            "top_titles": Counter(t for t in train.titles if t).most_common(TOP_TITLES),
            "eligible_per_scenario": _eligible(train),
        },
        "catalog": {
            "metadata_rows": s.n_metadata_rows,
            "duplicate_song_ids": s.n_metadata_duplicates,
            "tracks": cat.n_items,
            "tracks_in_train": int(seen_in_train.sum()),
            "unranked_share": _share(int(cat.is_unranked.sum()), cat.n_items),
            "collab_dim": dataset.collab.dim,
            "collab_coverage": _share(int(dataset.collab.has.sum()), cat.n_items),
            "audio_dim": None if dataset.audio is None else dataset.audio.dim,
            "audio_coverage": None
            if dataset.audio is None
            else _share(int(dataset.audio.has.sum()), cat.n_items),
            "artists": int(cat.artist.max()) + 1 if cat.n_items else 0,
            "albums": int(cat.album.max()) + 1 if cat.n_items else 0,
        },
        "test": {
            "playlists": len(test),
            "scenarios": _scenario_counts(test),
            "title_coverage": _share(int(test.has_title.sum()), len(test)),
            "track_occurrences_in_metadata": _share(s.test_track_occurrences_known, s.test_track_occurrences),
            "known_seeds_seen_in_train": _share(int(seen_in_train[test.items].sum()), len(test.items)),
        },
        "warnings": list(schema_warnings or []),
    }


def format_summary(summary: dict[str, Any]) -> str:
    """Human-readable text version of :func:`summarise`."""
    tr, ca, te = summary["train"], summary["catalog"], summary["test"]
    lines = [
        "== Train playlists",
        f"in files {tr['playlists_in_files']:,} | selected {tr['playlists_selected']:,} | "
        f"loaded {tr['playlists_loaded']:,} (dropped too short: {tr['dropped_too_short']:,})",
        "raw length   " + _fmt_dist(tr["raw_length"]),
        "known length " + _fmt_dist(tr["known_length"]),
        f"track occurrences found in metadata: {tr['track_occurrences_in_metadata']:.2%}",
        f"title coverage {tr['title_coverage']:.2%} | distinct normalised titles {tr['distinct_titles']:,}",
        "top titles: " + ", ".join(f"{t!r} ({n:,})" for t, n in tr["top_titles"]),
        "playlists long enough per scenario: "
        + ", ".join(f"{k} {v:,}" for k, v in tr["eligible_per_scenario"].items()),
        "",
        "== Catalogue",
        f"metadata rows {ca['metadata_rows']:,} (duplicate song_id: {ca['duplicate_song_ids']:,}) | "
        f"catalogue {ca['tracks']:,} | in train {ca['tracks_in_train']:,}",
        f"artists {ca['artists']:,} | albums {ca['albums']:,} | unranked {ca['unranked_share']:.2%}",
        f"collaborative emb dim {ca['collab_dim']} coverage {ca['collab_coverage']:.2%} | audio "
        + (
            "not loaded"
            if ca["audio_dim"] is None
            else f"dim {ca['audio_dim']} coverage {ca['audio_coverage']:.2%}"
        ),
        "",
        "== Test input",
        f"playlists {te['playlists']:,} | title coverage {te['title_coverage']:.2%}",
        f"track occurrences found in metadata: {te['track_occurrences_in_metadata']:.2%} | "
        f"known seeds seen in train: {te['known_seeds_seen_in_train']:.2%}",
        f"{'scenario':<14}{'found':>8}{'expected':>10}",
    ]
    for name, row in te["scenarios"].items():
        expected = "" if row["expected"] is None else f"{row['expected']:,}"
        flag = "" if row["expected"] in (None, row["found"]) else "  <-- differs"
        lines.append(f"{name:<14}{row['found']:>8,}{expected:>10}{flag}")
    if summary["warnings"]:
        lines += ["", "== Warnings", *summary["warnings"]]
    return "\n".join(lines)


def _distribution(values: np.ndarray) -> dict[str, float]:
    if len(values) == 0:
        return {}
    q = np.quantile(values, QUANTILES)
    out = {f"p{int(p * 100)}": float(v) for p, v in zip(QUANTILES, q, strict=True)}
    out["mean"] = float(np.mean(values))
    return out


def _fmt_dist(d: dict[str, float]) -> str:
    return " | ".join(f"{k} {v:,.1f}" if k == "mean" else f"{k} {v:,.0f}" for k, v in d.items())


def _share(part: int, total: int) -> float:
    return part / total if total else 0.0


def _eligible(train: Playlists) -> dict[str, int]:
    """Training playlists with at least one hidden track left after cutting the scenario's seeds."""
    lengths = train.lengths
    return {str(s.scenario): int((lengths > s.n_seeds).sum()) for s in TEST_MIX}


def _scenario_counts(test: Playlists) -> dict[str, dict[str, int | None]]:
    counts = Counter(str(s) for s in test.scenarios) if test.scenarios is not None else Counter()
    out: dict[str, dict[str, int | None]] = {}
    for scenario in Scenario:
        spec = SPEC_BY_SCENARIO.get(scenario)
        out[str(scenario)] = {
            "found": counts.get(str(scenario), 0),
            "expected": spec.test_count if spec else None,
        }
    return out
