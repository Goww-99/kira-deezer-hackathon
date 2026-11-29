# FINAL C-light — MacBook Pro M4 Pro (2026-11-29)

Code: `584b3f2`. The **original level-5 frames** (`level5/`: 30k ranker playlists, 11 generators, no svd) + late
features; 3 LightGBM + 1 CatBoost (2000 iterations), no zoo (07:30 CHANGE). The full FINAL C (zoo, 2 CatBoost)
was stopped at 07:06 after its first step, without results.

## Command

```bash
caffeinate -i python -m deezer_apc run --level 5 --config configs/mac_m4pro.yaml \
  --set data.audio_center=true \
  --set ranking.lgbm_bag=3 --set ranking.catboost_bag=1 --set ranking.catboost_iterations=2000 \
  --set plus.late_features=true
```

## Checks

| Check | Result |
|---|---|
| Frames | `level 5: reusing saved feature frames (only the ranker is retrained)` (no "do not match") |
| SASRec | loaded `level5/sasrec_plus_19e45701.pt`, not retrained; scores 72.0% / 70.3% / 71.8% of rows |
| Late features | 324.2 s (saved frames) + 113.8 s (test frame) |
| LightGBM best iterations | 301 / 384 / 610 (3,450,504 rows) |
| CatBoost best iteration | 757 (609 s; early-stopped well below 2000) |
| Train rankers total | 835.5 s |

## Val-B comparison

| model | overall | title_only | title_1 | first5 | first10 | title_10 | title_25rand |
|---|---|---|---|---|---|---|---|
| blend | 0.1718 | 0.0988 | 0.1502 | 0.1731 | 0.1718 | 0.1733 | 0.2584 |
| LightGBM | 0.1968 | 0.0958 | 0.1678 | 0.1941 | 0.2022 | 0.2006 | 0.3063 |
| CatBoost | 0.1965 | 0.0977 | 0.1666 | 0.1957 | 0.2002 | 0.2001 | 0.3058 |
| LightGBM + CatBoost | 0.1970 | 0.0974 | 0.1672 | 0.1951 | 0.2011 | 0.2008 | 0.3061 |
| **per-scenario choice** | **0.1971** | 0.0988 | 0.1666 | 0.1951 | 0.2022 | 0.2006 | 0.3063 |

Per-scenario choice (on 2,501 held-out Val-A playlists): default / first5 LightGBM + CatBoost, title_25rand / first10 /
title_10 LightGBM, title_1 CatBoost, title_only blend.

## Chosen model (per-scenario choice) on Val-B

**SCORE 0.1971 | NDCG@50 0.2249 | Recall@50 0.1754** (4,999 playlists)

| scenario | score | ndcg | recall | playlists |
|---|---|---|---|---|
| title_only | 0.0988 | 0.1174 | 0.0853 | 501 |
| title_1 | 0.1666 | 0.2010 | 0.1422 | 487 |
| first5 | 0.1951 | 0.2270 | 0.1710 | 507 |
| first10 | 0.2022 | 0.2263 | 0.1828 | 516 |
| title_10 | 0.2006 | 0.2261 | 0.1803 | 2,500 |
| title_25rand | 0.3063 | 0.3491 | 0.2729 | 488 |

Same `level5/` frames without late features (level 5 + SASRec, 2026-11-28): 0.1951 -> **0.1971 (+0.0020)**.
Late features in the top 25: `art_aff` #6 (0.0286), `artist_pop_rank` #13, `album_pop_rank` #19, `trans5_last` #21.

## VERDICT

`VERDICT: NOT better (0.1971 vs 0.1977, -0.0006; margin 0.001) -> keep the submission of level 5 5_ranker_plus of 2026-11-29 06:53:13` (FINAL B)

- Submission (not used, not uploaded): `outputs/submissions/submission_5_20261129-084842.csv` (submission OK, 350,000 rows)
- **Rank export (for blend):** `outputs/exports/ranks_mac_m4pro_20261129-084915.parquet` (4,379,381 rows, Val-B 0.1971)

## Time and memory

- Wall time **1,582 s (26 min)**, 08:22:55 -> 08:49:17 (much faster than the ~60–70 min estimate: smaller frames,
  CatBoost stopped at 757).
- Peak RSS **9.3 GB** (peak memory footprint 22.7 GB), 0 swaps.

## Exports ready for the blend (not started; waiting for instructions)

| run | Val-B | export |
|---|---|---|
| FINAL B | 0.1977 | `outputs/exports/ranks_mac_m4pro_final_20261129-065949.parquet` |
| FINAL D | 0.1974 | `outputs/exports/ranks_mac_m4pro_final_20261129-082235.parquet` |
| FINAL C-light | 0.1971 | `outputs/exports/ranks_mac_m4pro_20261129-084915.parquet` |
