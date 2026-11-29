"""Validate title-and-prefix replay on cached Level 2 candidates without model training."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

from deezer_apc.candidates.blend import top_items
from deezer_apc.data import cache
from deezer_apc.domain.types import BLEND, ITEM, N_RECOMMENDATIONS, PLAYLIST_ID
from deezer_apc.evaluation.metrics import evaluate_predictions
from deezer_apc.submission.writer import fill_predictions


def replay(base, votes, part: int, count: int) -> tuple[np.ndarray, int]:
    predictions = base.copy()
    changed = 0
    for (side, row), tracks in votes.items():
        if side != part or not count:
            continue
        added = [track for track, _ in tracks.most_common(count)]
        old = [track for track in predictions[row] if track not in added]
        predictions[row] = (added + old)[:N_RECOMMENDATIONS]
        changed += bool(added)
    return predictions, changed


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache_root", type=Path, help="profile cache containing dataset, validation and level2")
    args = parser.parse_args()
    root = args.cache_root
    cached = cache.load_split(root / "validation")
    if cached is None:
        parser.error("frozen validation split missing")
    split, manifest = cached
    pool_dir = root / "level2"
    if cache.load_json(pool_dir / "meta.json")["split_id"] != manifest["split_id"]:
        parser.error("Level 2 pool and validation split disagree")
    train = cache._load_playlists(root / "dataset", "train")
    scenario = split.queries.scenarios.astype(str) == "title_10"
    a, b = (split.select(scenario & (split.parts == part)) for part in ("A", "B"))
    ids = set(a.queries.ids) | set(b.queries.ids)
    frame = pd.read_parquet(pool_dir / "cand_val.parquet", columns=[PLAYLIST_ID, ITEM, BLEND])
    frame = frame[frame[PLAYLIST_ID].isin(ids)]
    held_out = pd.Index(train.ids).isin(split.queries.ids)
    fallback = np.argsort(-np.bincount(train.select(~held_out).items), kind="stable")
    base = []
    for part in (a, b):
        queries = part.queries
        rows = frame[frame[PLAYLIST_ID].isin(queries.ids)]
        top = top_items(rows, BLEND, queries.ids, N_RECOMMENDATIONS)
        base.append(fill_predictions(top, queries, fallback))

    reference = evaluate_predictions(base[1], b)
    print(f"Split {manifest['split_id']} | title_10 baseline {reference.score:.5f} | {len(b)} Val-B", flush=True)
    for length in (10, 7, 5):
        index = defaultdict(list)
        for side, part in enumerate((a, b)):
            for row, title in enumerate(part.queries.titles):
                if title:
                    seeds = part.queries.tracks(row)
                    index[title, tuple(seeds[:length])].append((side, row, seeds))
        eligible = np.flatnonzero(pd.Index(train.titles).isin({title for title, _ in index}) & ~held_out)
        votes = defaultdict(Counter)
        for row in eligible:
            tracks = train.tracks(int(row))
            key = train.titles[row], tuple(tracks[:length])
            for side, query, seeds in index.get(key, ()):
                if len(tracks) > 10 and np.isin(tracks[:10], seeds).sum() >= 8:
                    extras = tracks[10:][~np.isin(tracks[10:], seeds)]
                    votes[side, query].update(map(int, extras))
        count = max(
            (0, 3, 10, 20),
            key=lambda k: evaluate_predictions(replay(base[0], votes, 0, k)[0], a).score,
        )
        predictions, changed = replay(base[1], votes, 1, count)
        report = evaluate_predictions(predictions, b)
        print(
            f"prefix={length} | insert={count} | matches={changed}/{len(b)} | score={report.score:.5f} "
            f"| delta={report.score - reference.score:+.5f} | recall={report.recall:.5f}",
            flush=True,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
