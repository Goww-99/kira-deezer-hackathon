"""Test recall-oriented rank fusion on the frozen split, without fitting new base models."""

from pathlib import Path

import numpy as np

from deezer_apc.config import load_settings
from deezer_apc.data.loader import load_dataset
from deezer_apc.evaluation.reports import compare_reports
from deezer_apc.pipelines.blend_exports import _evaluate, _load, _merge
from deezer_apc.pipelines.common import fill_order, get_split, training_without


def main():
    settings = load_settings("configs/mac_air.yaml")
    data = load_dataset(settings)
    frozen = get_split(settings, data)
    if frozen.split_id != "1af2c75a20":
        raise ValueError("Unexpected frozen split")
    split = frozen.split
    val_b = split.select(split.parts == "B")
    counts = np.bincount(training_without(data, split).items, minlength=data.catalog.n_items)
    fallback = fill_order(counts, data.catalog)
    paths = [
        Path("outputs/exports/ranks_mac_m4pro_final_20261129-065949.parquet"),
        Path("outputs/exports/ranks_mac_air_r25k_20261129-080447.parquet"),
    ]
    pro, air = [_load(path, data, frozen, val_b, fallback, set()) for path in paths]
    choice = pro.choice_ids & air.choice_ids
    val_a = split.select((split.parts == "A") & np.isin(split.queries.ids, list(choice)))
    pool = _merge([pro.val, air.val], [pro.name, air.name], 300)
    weights = (0.0, 0.15, 0.3, 0.5, 0.75, 1.0)
    variants = [(scale, weight) for scale in ("linear", "log", "rrf") for weight in weights]

    def score(frame, scale, weight):
        first = frame[f"rank_{pro.name}"].to_numpy()
        second = frame[f"rank_{air.name}"].to_numpy()
        if scale == "log":
            first, second = np.log1p(first), np.log1p(second)
        if scale == "rrf":
            first, second = -1 / (60 + first), -1 / (60 + second)
        return -((1 - weight) * first + weight * second)

    a = pool[pool.playlist_id.isin(val_a.queries.ids)].copy()
    print(f"Val-A choice playlists: {len(val_a):,}")
    results = {}
    for scale, weight in variants:
        a["score"] = score(a, scale, weight)
        result = _evaluate(a, "score", val_a, fallback)
        results[scale, weight] = result
        print(f"{scale:6} Air={weight:.2f} score={result.score:.6f} recall={result.recall:.6f}")

    best = max(results, key=lambda key: results[key].score)
    recall_best = max(
        (key for key in results if results[key].score >= results["linear", 0.0].score),
        key=lambda key: results[key].recall,
    )
    reports = {"Pro FINAL B": pro.report, "Air FINAL-S2": air.report}
    b = pool[pool.playlist_id.isin(val_b.queries.ids)].copy()
    for label, key in [("Val-A score pick", best), ("Val-A recall pick", recall_best)]:
        print(f"{label}: {key}")
        b["score"] = score(b, *key)
        reports[label] = _evaluate(b, "score", val_b, fallback)

    by_scenario = {}
    b["score"] = score(b, "linear", 0.0)
    for scenario in results[best].per_scenario.index:
        field = "score"
        key = max(results, key=lambda item: results[item].per_scenario.at[scenario, field])
        ids = val_b.queries.ids[val_b.queries.scenarios == scenario]
        mask = b.playlist_id.isin(ids)
        b.loc[mask, "score"] = score(b.loc[mask], *key)
        by_scenario[str(scenario)] = key
    print(f"Val-A per-scenario picks: {by_scenario}")
    reports["Per-scenario pick"] = _evaluate(b, "score", val_b, fallback)
    print(compare_reports(reports))
    for label, result in reports.items():
        print(f"{label}: score={result.score:.6f} ndcg={result.ndcg:.6f} recall={result.recall:.6f}")


if __name__ == "__main__":
    main()
