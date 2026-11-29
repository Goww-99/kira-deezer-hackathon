# FINAL B — MacBook Pro M4 Pro (2026-11-29)

Code: `cf97444`. Saved `_final` frames reused (45k ranker playlists, 12 generators incl. svd), SASRec loaded, not retrained.

## Command

```bash
caffeinate -i python -m deezer_apc run --level 5 --config configs/mac_m4pro.yaml \
  --set plus.tag=_final \
  --set "plus.generators=[pop, title, title_enc, cooc, item_knn, user_knn, ease, emb, audio, artist, rp3, svd]" \
  --set plus.ranker_playlists=45000 \
  --set ranking.lgbm_bag=3 --set ranking.catboost_bag=2 --set ranking.catboost_iterations=2000 \
  --set "ranking.zoo=[{lgbm_truncation_level: 200}, {catboost_loss: QuerySoftMax}, {lgbm_objective: binary}]" \
  --set data.audio_center=true --set plus.late_features=true
```

## Checks

| Check | Result |
|---|---|
| Frames | `level 5: reusing saved feature frames (only the ranker is retrained)` (no "do not match") |
| SASRec | loaded `level5_final/sasrec_plus_19e45701.pt`, not retrained; scores 73.5% / 71.5% / 73.3% of rows |
| Late features, saved frames | **420.3 s** |
| Late features, test frame | **116.9 s** (total ~9 min, well under 45 min; no failure) |
| LightGBM best iterations (bag of 3) | 577 / 523 / 703 |
| CatBoost best iterations (bag of 2, max 2000) | **1822 / 1956** (1941 s / 2082 s; close to the cap) |
| Zoo | zoo0 trunc 200: 446 · zoo1 CatBoost QuerySoftMax: 832 (1339 s) · zoo2 binary: 892 |
| Train rankers total | 6066 s |

## Val-B comparison

| model | overall | title_only | title_1 | first5 | first10 | title_10 | title_25rand |
|---|---|---|---|---|---|---|---|
| blend | 0.1707 | 0.0996 | 0.1510 | 0.1712 | 0.1655 | 0.1731 | 0.2558 |
| LightGBM | 0.1969 | 0.0975 | 0.1680 | 0.1942 | 0.1986 | 0.2011 | 0.3069 |
| CatBoost | 0.1973 | 0.0989 | 0.1696 | 0.1964 | 0.1992 | 0.2006 | 0.3072 |
| LightGBM + CatBoost | 0.1975 | 0.0985 | 0.1696 | 0.1955 | 0.1992 | 0.2012 | 0.3077 |
| zoo0 (trunc 200) | 0.1961 | 0.0973 | 0.1672 | 0.1938 | 0.1985 | 0.1999 | 0.3055 |
| zoo1 (QuerySoftMax) | 0.1940 | 0.0992 | 0.1684 | 0.1937 | 0.1947 | 0.1970 | 0.3001 |
| zoo2 (binary) | 0.1950 | 0.0994 | 0.1667 | 0.1948 | 0.1967 | 0.1977 | 0.3049 |
| all models | 0.1973 | 0.0988 | 0.1689 | 0.1971 | 0.1988 | 0.2008 | 0.3073 |
| **per-scenario choice** | **0.1977** | 0.0996 | 0.1689 | 0.1971 | 0.1992 | 0.2012 | 0.3073 |

Per-scenario choice (on 2,501 held-out Val-A playlists): default CatBoost, title_only blend, title_1 / first5 / title_25rand all models, first10 / title_10 LightGBM + CatBoost.

## Chosen model (per-scenario choice) on Val-B

**SCORE 0.1977 | NDCG@50 0.2256 | Recall@50 0.1759** (4,999 playlists)

| scenario | score | ndcg | recall | playlists |
|---|---|---|---|---|
| title_only | 0.0996 | 0.1186 | 0.0859 | 501 |
| title_1 | 0.1689 | 0.2048 | 0.1437 | 487 |
| first5 | 0.1971 | 0.2282 | 0.1735 | 507 |
| first10 | 0.1992 | 0.2243 | 0.1792 | 516 |
| title_10 | 0.2012 | 0.2265 | 0.1809 | 2,500 |
| title_25rand | 0.3073 | 0.3505 | 0.2736 | 488 |

vs FINAL (same frames, no late features): 0.1950 -> **0.1977 (+0.0027)**. Gain on every seeded scenario.

## LightGBM feature importance (share of gain), top 15

| # | feature | gain |
|---|---|---|
| 1 | blend | 0.4798 |
| 2 | n_gens_top50 | 0.0645 |
| 3 | s_sasrec | 0.0291 |
| 4 | z_cooc | 0.0281 |
| 5 | album_count | 0.0270 |
| 6 | best_rank | 0.0246 |
| 7 | r_rp3 | 0.0241 |
| **8** | **art_aff** (late) | 0.0231 |
| 9 | r_cooc | 0.0217 |
| 10 | z_user_knn | 0.0165 |
| 11 | album_share | 0.0146 |
| 12 | plist_pop | 0.0126 |
| 13 | c_sasrec | 0.0123 |
| 14 | fit | 0.0121 |
| **15** | **artist_pop_rank** (late) | 0.0106 |

Late features: `art_aff` #8, `artist_pop_rank` #15, `album_pop_rank` #23 (0.0064). `trans1_last` / `trans5_last` /
`trans5_last3` are **not in the printed top 25** (each < 0.0059).

## VERDICT

`VERDICT: NEW BEST 0.1977 (+0.0026 vs 0.1951, level 5 5_ranker_plus of 2026-11-28 23:43:29)`

- Submission: `outputs/submissions/submission_5_20261129-065914.csv` — submission OK, 350,000 rows, 7,000 playlists
  (not uploaded; the team decides).
- **Rank export (for blend):** `outputs/exports/ranks_mac_m4pro_final_20261129-065949.parquet` (4,379,379 rows, Val-B 0.1977)

## Time and memory

- Wall time **7,479 s (2 h 05 min)**, 04:55:12 -> 06:59:51. Ranker training 101 min of it (CatBoost 2000 iterations ~90 min).
- Peak RSS **10.9 GB** (peak memory footprint 27.1 GB incl. compressed), 0 swaps; memory_pressure free >= 33% during training.

## Next

FINAL B is within 0.0015 of FINAL (it is above it), so **FINAL C** runs next (started 07:01), then the blend.
