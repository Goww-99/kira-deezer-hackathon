# Run report — tune 5 (level-5 ranker settings) on real data (2026-11-28)

```
Commit: 2d7fd2f (code = d4ceb2d, clean)   Machine: MacBook Pro M4 Pro, 24 GB   Preset: mac_m4pro
Command: caffeinate -i python -m deezer_apc tune --level 5 --config configs/mac_m4pro.yaml
Result: OK   Time: 35 min 24 s   Peak RSS: 7.0 GB
```

Input: the saved level-5 feature frames (`data/cache/mac_m4pro/level5/`, from the 18:55 level-5 run). Full Val-B.
No submission written; presets not edited.

## Table (Val-B, best first)

```
  model                                overall    title_only       title_1        first5       first10      title_10  title_25rand
  ranking.lgbm_objective=lambdarank     0.1938        0.0988        0.1656        0.1933        0.1982        0.1966        0.3003
  ranking.catboost_depth=8              0.1937        0.0982        0.1653        0.1940        0.1976        0.1963        0.3017
  current settings                      0.1937        0.0988        0.1654        0.1933        0.1982        0.1963        0.3011
  ranking.lgbm_bag=3                    0.1937        0.0988        0.1654        0.1933        0.1982        0.1963        0.3011
  ranking.lgbm_num_leaves=127           0.1937        0.0988        0.1654        0.1933        0.1982        0.1963        0.3011
  ranking.catboost_iterations=2000      0.1937        0.0988        0.1654        0.1933        0.1982        0.1963        0.3011
  ranking.per_scenario=false            0.1935        0.0970        0.1654        0.1933        0.1982        0.1963        0.3011
```

**Per-model scores behind each row:**

| Variant | blend | LightGBM | CatBoost | LGBM + Cat | per-scenario | chosen |
|---|---|---|---|---|---|---|
| **lambdarank** | 0.1718 | **0.1932** | 0.1935 | **0.1937** | **0.1938** | per-scenario |
| catboost_depth=8 | 0.1718 | 0.1731 | **0.1937** | 0.1876 | 0.1937 | CatBoost |
| current (rank_xendcg) | 0.1718 | 0.1731 | 0.1935 | 0.1873 | 0.1937 | per-scenario |
| lgbm_bag=3 | 0.1718 | 0.1754 | 0.1935 | 0.1879 | 0.1937 | per-scenario |
| num_leaves=127 | 0.1718 | 0.1748 | 0.1935 | 0.1880 | 0.1937 | per-scenario |
| catboost_iterations=2000 | 0.1718 | 0.1731 | 0.1935 | 0.1873 | 0.1937 | per-scenario |
| per_scenario=false | 0.1718 | 0.1731 | 0.1935 | 0.1873 | — | CatBoost |

LightGBM best iteration per variant:
- `rank_xendcg` (current, bag × 3, 127 leaves, per_scenario=false, CatBoost variants): **1**, in every case.
- `lambdarank`: **409**.

CatBoost best iteration:
- 794 (depth 6, both with the 1,000 and the 2,000 cap);
- 859 (depth 8).

## Reading

1. **The level-5 LightGBM problem is the objective.** With `rank_xendcg`, LightGBM stops at iteration 1 on the
   3.45M level-5 rows, whatever the seeds (bag 3) or leaves (127). With `lambdarank` it trains to iteration 409, and
   LightGBM alone goes from **0.1731 to 0.1932** (+0.020), on par with CatBoost.
   `rank_xendcg` was the tune-3 winner on level 3 (457k rows), but it does not carry over to level 5.
2. **Overall gain is small (+0.0001) because CatBoost already carried level 5.** The real benefit is robustness:
   - With lambdarank the LightGBM + CatBoost average is 0.1937. With rank_xendcg the average *costs* ~0.006 (0.1873).
   - Any future average, ensemble or level-6 blend that includes LightGBM needs lambdarank at level 5.
   - Suggestion: **set `ranking.lgbm_objective: lambdarank` for level 5** (keep rank_xendcg for level 3 if wanted).
     The objective could become a per-level setting.
3. **`catboost_iterations=2000` changes nothing:** early stopping already ends at 794 < 1,000.
4. **`catboost_depth=8`** reaches the same overall (0.1937), slightly better on first5 / title_25rand and worse on
   title_only / first10. CatBoost alone goes from 0.1935 to 0.1937. That is noise; it is not worth the extra minute.
5. **`per_scenario=false` costs 0.0002** (title_only falls back to CatBoost: 0.0970 instead of the blend's 0.0988).
   Keep `per_scenario=true`.
6. **The level-5 rankers look saturated at ~0.1937 on these features.** Further gains have to come from features,
   pools, more ranker playlists or ensembling, not from ranker hyper-parameters.

## Next on the run machine

Noted on the branch: `da88729` (RUNNING.md: level 6 ensemble on branch `Kartikeya_2`; run order tune 5 → level 6 →
tune 4) and `ea11873` (level-5 smoke test fix). The run order is pending the user's decision.
