# Run report — tune 5, recall grid (2026-11-29, step 1 of 3)

```
Commit: e2671f8 (clean)   Machine: MacBook Pro M4 Pro, 24 GB   Preset: mac_m4pro
Command: caffeinate -i python -m deezer_apc tune --level 5 --config configs/mac_m4pro.yaml
Result: OK   Time: 1 h 29 min 45 s (23:54:54 → 01:24:39)   Peak RSS: 6.8 GB
```

Reuse check:
- ✅ dataset cache, saved level-5 frames and the saved SASRec (`level5/sasrec_plus_…pt`, `SASRec: loaded`) were all
  reused;
- SASRec features added: 72.0% of 10,829,318 / 70.3% of 3,450,504 rows;
- **no "do not match", no rebuild.**

The time is above the ~1 h estimate: CatBoost `PairLogit` alone took 2,265 s.

## Val-B table (full Val-B, 4,999 playlists, best first)

```
  model                                      overall    title_only       title_1        first5       first10      title_10  title_25rand
  ranking.lgbm_truncation_level=100           0.1953        0.0988        0.1664        0.1939        0.2007        0.1982        0.3032
  ranking.lgbm_truncation_level=200           0.1953        0.0988        0.1658        0.1939        0.1994        0.1983        0.3045
  ranking.catboost_metric=RecallAt:top=50     0.1952        0.0988        0.1666        0.1946        0.1991        0.1980        0.3043
  current settings                            0.1952        0.0988        0.1665        0.1947        0.1994        0.1979        0.3045
  ranking.catboost_loss=QuerySoftMax          0.1952        0.0976        0.1672        0.1931        0.2008        0.1980        0.3041
  ranking.catboost_loss=PairLogit             0.1949        0.0988        0.1670        0.1947        0.1987        0.1977        0.3022
```

## Model behind each row

```
  ranking.lgbm_truncation_level=100: per-scenario choice  [NDCG 0.2223, Recall 0.1741]  (blend 0.1718, LightGBM 0.1941, CatBoost 0.1947, LightGBM + CatBoost 0.1951, per-scenario choice 0.1953)
  ranking.lgbm_truncation_level=200: per-scenario choice  [NDCG 0.2222, Recall 0.1742]  (blend 0.1718, LightGBM 0.1941, CatBoost 0.1947, LightGBM + CatBoost 0.1950, per-scenario choice 0.1953)
  ranking.catboost_metric=RecallAt:top=50: per-scenario choice  [NDCG 0.2223, Recall 0.1740]  (blend 0.1718, LightGBM 0.1943, CatBoost 0.1948, LightGBM + CatBoost 0.1949, per-scenario choice 0.1952)
  current settings: per-scenario choice  [NDCG 0.2223, Recall 0.1740]  (blend 0.1718, LightGBM 0.1943, CatBoost 0.1947, LightGBM + CatBoost 0.1949, per-scenario choice 0.1952)
  ranking.catboost_loss=QuerySoftMax: LightGBM + CatBoost  [NDCG 0.2219, Recall 0.1742]  (blend 0.1718, LightGBM 0.1943, CatBoost 0.1929, LightGBM + CatBoost 0.1952, per-scenario choice 0.1951)
  ranking.catboost_loss=PairLogit: per-scenario choice  [NDCG 0.2216, Recall 0.1739]  (blend 0.1718, LightGBM 0.1943, CatBoost 0.1942, LightGBM + CatBoost 0.1949, per-scenario choice 0.1949)
```

Best iterations:
- LightGBM: 307 (current, QuerySoftMax, PairLogit, RecallAt variants), 381 (truncation 100), 387 (truncation 200);
- CatBoost: 889 (current), 912 (QuerySoftMax), 987 (PairLogit, 2,265 s), 899 (RecallAt:top=50).

## Recall@k on Val-B (R@50 / R@100 / R@200 / pool)

```
  ranking.lgbm_truncation_level=100: R@50 0.1741  R@100 0.2381  R@200 0.3071  pool 0.3905
  ranking.lgbm_truncation_level=200: R@50 0.1742  R@100 0.2378  R@200 0.3066  pool 0.3905
  ranking.catboost_metric=RecallAt:top=50: R@50 0.1740  R@100 0.2381  R@200 0.3065  pool 0.3905
  current settings: R@50 0.1740  R@100 0.2380  R@200 0.3064  pool 0.3905
  ranking.catboost_loss=QuerySoftMax: R@50 0.1742  R@100 0.2387  R@200 0.3073  pool 0.3905
  ranking.catboost_loss=PairLogit: R@50 0.1739  R@100 0.2388  R@200 0.3075  pool 0.3905
```

## Recall@k per scenario, best variant (`ranking.lgbm_truncation_level=100`)

```
                R@50   R@100   R@200    pool
scenario
title_only    0.0853  0.1190  0.1584  0.1792
title_1       0.1417  0.1997  0.2640  0.3421
first5        0.1700  0.2329  0.2975  0.3650
first10       0.1824  0.2521  0.3207  0.3957
title_10      0.1787  0.2445  0.3188  0.4178
title_25rand  0.2702  0.3562  0.4378  0.5374
overall       0.1741  0.2381  0.3071  0.3905
```

## Reading

1. **All six variants are within ±0.0003 overall and ±0.0003 Recall@50.** The recall-oriented losses and metrics do
   not move Recall@50 on these features. The ranker is saturated; recall must come from the pool and features.
2. **Near misses are large.** R@50 0.174 against R@100 0.238 against R@200 0.307: 13 points of hidden tracks sit at
   ranks 51–200. The pool ceiling (0.39) is still well above R@200.
3. **title_only is the weakest:** pool 0.179, R@50 0.085. It is limited by the title candidates, not by ranking.

## Rules for the FINAL RUN (RUNNING.md), applied to these numbers

| Rule | Evaluation | Result |
|---|---|---|
| `ranking.zoo`: 2 best by Recall with overall ≥ current − 0.0005 (= 0.1947) | Recall: truncation 200 **0.1742** (0.1953 ✓), QuerySoftMax **0.1742** (0.1952 ✓), truncation 100 0.1741, RecallAt 0.1740, PairLogit 0.1739 | **`[{lgbm_truncation_level: 200}, {catboost_loss: QuerySoftMax}]`** |
| `candidates.n_cand=250` if R@200 ≥ 0.8 × pool for the best variant | truncation 100: R@200 0.3071 against 0.8 × 0.3905 = 0.3124 | **fails (0.786 × pool): keep 200** |

The audio rules follow from step 2 (the audio study, next).
