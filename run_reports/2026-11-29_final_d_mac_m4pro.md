# FINAL D (stage-2 reranker) — MacBook Pro M4 Pro (2026-11-29)

Code: `584b3f2`. FINAL B's saved `_final` frames + late features, lighter stage 1 (3 LightGBM, 1 CatBoost, no zoo,
no per-scenario choice) + the new stage-2 reranker (`ranking.s2_enable`).

## Command

```bash
caffeinate -i python -m deezer_apc run --level 5 --config configs/mac_m4pro.yaml \
  --set plus.tag=_final \
  --set "plus.generators=[pop, title, title_enc, cooc, item_knn, user_knn, ease, emb, audio, artist, rp3, svd]" \
  --set plus.ranker_playlists=45000 \
  --set ranking.lgbm_bag=3 --set ranking.catboost_bag=1 --set ranking.catboost_iterations=2000 \
  --set data.audio_center=true --set plus.late_features=true \
  --set ranking.s2_enable=true --set ranking.per_scenario=false
```

## Checks

| Check | Result |
|---|---|
| Frames | `level 5: reusing saved feature frames (only the ranker is retrained)` (no "do not match") |
| SASRec | loaded `level5_final/sasrec_plus_19e45701.pt`, not retrained |
| Late features | 421.7 s (saved frames) + 117.0 s (test frame) |
| Stage 1 LightGBM best iterations | 577 / 523 / 703 |
| Stage 1 CatBoost best iteration | 1822 (1989 s) |
| **Stage 2 LightGBM best iterations** | **45** (425,000 rows, 21 s) — **below the expected > 50** · **168** (425,170 rows, 32 s) — OK |
| Stage 2 drift check | Val-B: mean p_avg at rank 1 -0.2285, at rank 50 -49.8286 · test: -0.2215 / -49.7830 |

## Stage-2 line (full)

```
stage 2: K=150, base=p_avg, alpha=0.5, best iterations=[45, 168], out-of-fold Val-A score base=0.1963 stage 2=0.1967 (delta +0.0003); alphas 0.0: 0.1960, 0.25: 0.1963, 0.5: 0.1967, 0.75: 0.1966, 1.0: 0.1963; Val-A Recall@150 of the base (bound) 0.2815; 65s
```

## Val-B comparison

| model | overall | title_only | title_1 | first5 | first10 | title_10 | title_25rand |
|---|---|---|---|---|---|---|---|
| blend | 0.1707 | 0.0996 | 0.1510 | 0.1712 | 0.1655 | 0.1731 | 0.2558 |
| LightGBM | 0.1969 | 0.0975 | 0.1680 | 0.1942 | 0.1986 | 0.2011 | 0.3069 |
| **CatBoost** (chosen) | **0.1974** | 0.0986 | 0.1694 | 0.1959 | 0.1994 | 0.2011 | 0.3063 |
| LightGBM + CatBoost | 0.1974 | 0.0984 | 0.1698 | 0.1952 | 0.1990 | 0.2013 | 0.3062 |
| stage 2 | 0.1973 | 0.0981 | 0.1691 | 0.1951 | 0.1993 | 0.2012 | 0.3063 |

NDCG / Recall: the run prints them only for the chosen model (CatBoost):
**SCORE 0.1974 | NDCG@50 0.2254 | Recall@50 0.1756** (4,999 playlists). The log and `outputs/experiments.csv`
give only the overall score of `stage 2` (0.1973) and of `LightGBM + CatBoost` (0.1974), not their NDCG / Recall.

| scenario (CatBoost) | score | ndcg | recall | playlists |
|---|---|---|---|---|
| title_only | 0.0986 | 0.1179 | 0.0847 | 501 |
| title_1 | 0.1694 | 0.2048 | 0.1445 | 487 |
| first5 | 0.1959 | 0.2269 | 0.1723 | 507 |
| first10 | 0.1994 | 0.2246 | 0.1793 | 516 |
| title_10 | 0.2011 | 0.2269 | 0.1806 | 2,500 |
| title_25rand | 0.3063 | 0.3478 | 0.2737 | 488 |

Reading: stage 2 is +0.0003 out of fold on Val-A but -0.0001 on Val-B vs `LightGBM + CatBoost` (within noise).
One of the two stage-2 folds stopped at iteration 45 (< 50), so it early-stops almost at once. The stage-1 base
(Val-A Recall@150 0.2815) leaves room, but the reranker does not find it with these settings.

## VERDICT

`VERDICT: NOT better (0.1974 vs 0.1977, -0.0003; margin 0.001) -> keep the submission of level 5 5_ranker_plus of 2026-11-29 06:53:13` (FINAL B)

Pick rule for stage 2 (NEW BEST > 0.1987 and OOF delta > 0): **not met** — FINAL D's file is not used; its export
can still go into the blend.

- Submission (not used, not uploaded): `outputs/submissions/submission_5_20261129-082159.csv` (submission OK, 350,000 rows)
- **Rank export (for blend):** `outputs/exports/ranks_mac_m4pro_final_20261129-082235.parquet` (4,379,379 rows, Val-B 0.1974)

## Time and memory

- Wall time **3,424 s (57 min)**, 07:25 -> 08:22:37 (ranker training 40 min, stage 2 ~5 min).
- Peak RSS **8.2 GB** (peak memory footprint 25.3 GB), 0 swaps.

## Next

FINAL C-light started 08:23 (~60–70 min). Blend waits for instructions.
