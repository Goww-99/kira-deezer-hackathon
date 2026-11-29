"""Evaluate pseudo-relevance feedback on a saved rank export."""

import time
from pathlib import Path

import numpy as np
import pandas as pd

from deezer_apc.config import load_settings
from deezer_apc.data import cache
from deezer_apc.data.loader import load_dataset
from deezer_apc.evaluation.metrics import evaluate_predictions
from deezer_apc.pipelines.common import fill_order, get_split, training_without
from deezer_apc.submission.writer import fill_predictions, write_submission

EXPORT = Path("outputs/exports/ranks_mac_m4pro_final_20261129-065949.parquet")
WEIGHTS = (0.0, 0.05, 0.1, 0.15, 0.2, 0.3)


def make_matrix(frame, ids, catalog):
    """Align the first 150 exported candidates with playlist and catalogue indices."""
    rows = pd.Index(ids.astype(str)).get_indexer(frame.playlist_id.to_numpy())
    items = catalog.get_indexer(frame.song_id.to_numpy())
    ranks = frame["rank"].to_numpy()
    valid = (rows >= 0) & (items >= 0) & (ranks >= 0) & (ranks < 150)
    matrix = np.full((len(ids), 150), -1, dtype=np.int32)
    matrix[rows[valid], ranks[valid]] = items[valid]
    return matrix


def similarities(matrix, embeddings):
    """Return mean and maximum cosine scores for each playlist's candidates."""
    results = np.zeros((2, len(matrix), 140), np.float32)
    for i, row in enumerate(matrix):
        seeds = row[:10]
        seeds = seeds[(seeds >= 0) & embeddings.has[np.maximum(seeds, 0)]]
        candidates = row[10:]
        valid = (candidates >= 0) & embeddings.has[np.maximum(candidates, 0)]
        if not len(seeds) or not valid.any():
            continue
        cosine = embeddings.vectors(candidates[valid]) @ embeddings.vectors(seeds).T
        results[0, i, valid] = cosine.mean(axis=1)
        results[1, i, valid] = cosine.max(axis=1)
    return results


def rerank(matrix, similarity, weight):
    """Preserve the top ten and rerank the remaining candidates by mixed score."""
    values = similarity.copy()
    valid = matrix[:, 10:] >= 0
    count = valid.sum(axis=1, keepdims=True).clip(min=1)
    mean = (values * valid).sum(axis=1, keepdims=True) / count
    std = np.sqrt((((values - mean) * valid) ** 2).sum(axis=1, keepdims=True) / count)
    z = np.divide(values - mean, std, out=np.zeros_like(values), where=std > 0)
    low = np.where(valid, z, np.inf).min(axis=1, keepdims=True)
    high = np.where(valid, z, -np.inf).max(axis=1, keepdims=True)
    span = high - low
    scaled = np.divide(z - low, span, out=np.zeros_like(z), where=np.isfinite(span) & (span > 0))
    score = (1 - weight) * (1 - np.arange(11, 151) / 150) + weight * scaled
    score[~valid] = -np.inf
    order = np.argsort(-score, axis=1, kind="stable")
    return np.concatenate((matrix[:, :10], np.take_along_axis(matrix[:, 10:], order, axis=1)), axis=1)


def main():
    start = time.monotonic()
    settings = load_settings("configs/mac_air.yaml")
    dataset = load_dataset(settings)
    frozen = get_split(settings, dataset)
    frame, meta = cache.load_frame_with_meta(EXPORT)
    if frozen.split_id != "1af2c75a20" or meta["split_id"] != frozen.split_id:
        raise ValueError("Validation split does not match the export")
    split = frozen.split
    val = frame[frame.part == "val"]
    catalog = pd.Index(dataset.catalog.song_ids.astype(str))
    matrix = make_matrix(val, split.queries.ids, catalog)
    choice = (split.parts == "A") & pd.Index(split.queries.ids.astype(str)).isin(meta["choice_ids"])
    test_b = split.parts == "B"
    if not choice.any():
        raise ValueError("Export contains no Val-A choice playlists")
    fallback = fill_order(
        np.bincount(training_without(dataset, split).items, minlength=dataset.catalog.n_items),
        dataset.catalog,
    )

    def evaluate(rows, mask):
        part = split.select(mask)
        return evaluate_predictions(fill_predictions(rows[mask, :50], part.queries, fallback), part)

    baseline = evaluate(matrix, test_b)
    print(f"Baseline Val-B {baseline.score:.6f} (export {meta['val_b']:.6f})", flush=True)
    if abs(baseline.score - meta["val_b"]) > 0.0001:
        raise ValueError("Baseline does not reproduce the exported Val-B score")
    sims = similarities(matrix, dataset.collab)
    best = (-1.0, None, None)
    print("Val-A grid (choice playlists):", flush=True)
    for method, sim in zip(("mean", "max"), sims, strict=True):
        for weight in WEIGHTS:
            result = evaluate(rerank(matrix, sim, weight), choice)
            print(
                f"{method:4} w={weight:.2f} score={result.score:.6f} "
                f"ndcg={result.ndcg:.6f} recall={result.recall:.6f}",
                flush=True,
            )
            if result.score > best[0]:
                best = (result.score, method, weight)
    _, method, weight = best
    chosen = evaluate(rerank(matrix, sims[0 if method == "mean" else 1], weight), test_b)
    print(f"Chosen {method} w={weight:.2f}; Val-A playlists={choice.sum()}")
    print(f"Val-B baseline {baseline.score:.6f} chosen {chosen.score:.6f}")
    print(
        pd.DataFrame({"baseline": baseline.per_scenario.score, "prf": chosen.per_scenario.score}).to_string()
    )
    if chosen.score >= 0.1987:
        test_matrix = make_matrix(frame[frame.part == "test"], dataset.test.ids, catalog)
        test_sim = similarities(test_matrix, dataset.collab)[0 if method == "mean" else 1]
        full_pop = np.bincount(dataset.train.items, minlength=dataset.catalog.n_items)
        predictions = fill_predictions(
            rerank(test_matrix, test_sim, weight)[:, :50], dataset.test, fill_order(full_pop, dataset.catalog)
        )
        path = Path(settings.output.submissions_dir) / f"submission_prf_{time.strftime('%Y%m%d-%H%M%S')}.csv"
        result = write_submission(
            path, dataset.test, predictions, dataset.catalog.song_ids, settings.output.include_controls
        )
        print(f"DECISION UPLOAD {result.path}")
    else:
        print("DECISION KEEP final_b")
    print(f"Elapsed {time.monotonic() - start:.1f} seconds")


if __name__ == "__main__":
    main()
