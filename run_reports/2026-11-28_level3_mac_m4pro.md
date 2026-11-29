# Run report — level_3 learned ranker on real data (2026-11-28)

```
Commit: 90dfb13 (code = eaac0a2, clean)   Machine: MacBook Pro M4 Pro, 24 GB   Preset: mac_m4pro
Command: caffeinate -i python -m deezer_apc run --level 3 --config configs/mac_m4pro.yaml
Result: OK   Time: 3 min 18 s   Peak RSS: 9.3 GB   (libomp fix in place: no crash with torch + LightGBM)
```

Input: the level-2 pools from the 18:07 re-run (split `1af2c75a20`, built with **cooc_b = 2.0**). The preset's new
`cooc_b = 3.0` from eaac0a2 is not reflected in these pools.

## Result: Val-B 0.1819 (+0.0148 over level 2, +8.9%)

```
  model                  overall    title_only       title_1        first5       first10      title_10  title_25rand
  level 2 blend           0.1671        0.0980        0.1506        0.1655        0.1650        0.1687        0.2493
  LightGBM                0.1795        0.0931        0.1588        0.1801        0.1786        0.1818        0.2763
  CatBoost                0.1818        0.0977        0.1615        0.1806        0.1807        0.1839        0.2792
  LightGBM + CatBoost     0.1819        0.0960        0.1618        0.1810        0.1805        0.1842        0.2797
```

**Chosen: LightGBM + CatBoost.** SCORE **0.1819** · NDCG@50 0.2070 · Recall@50 0.1622 (4,999 playlists).

| Scenario | Level 2 | Level 3 | Δ |
|---|---|---|---|
| title_only | 0.0980 | 0.0960 | **−0.0020** |
| title_1 | 0.1506 | 0.1618 | +0.0112 |
| first5 | 0.1655 | 0.1810 | +0.0155 |
| first10 | 0.1650 | 0.1805 | +0.0155 |
| title_10 | 0.1687 | 0.1842 | +0.0155 |
| title_25rand | 0.2493 | 0.2797 | +0.0304 |

Score history on Val-B: level 1 0.1612 → level 2 0.1671 → **level 3 0.1819**.

## Checks against RUNNING.md

| Check | Result |
|---|---|
| Val-B rows: blend, LightGBM, CatBoost, average | ✅ |
| Ranker rows | ✅ 457,546 train, 114,585 early-stopping |
| LightGBM best iteration | ✅ **320**: real signal, not 1 |
| CatBoost best iteration | 634 of 1,000 (65 s on CPU, well under the 20-min limit) |
| Submission | ✅ 350,000 rows (7,000 + 0 control), header = `example.csv`, `check-submission` OK, **not uploaded** |
| `3_ranker` row in `outputs/experiments.csv` | ✅ |

## Feature importance (LightGBM, share of gain): top 10

```
blend 0.427 · z_cooc 0.063 · n_gens_top50 0.038 · album_count 0.030 · fit 0.022 ·
best_rank 0.022 · plist_pop 0.021 · r_cooc 0.019 · z_user_knn 0.018 · cos_last 0.017
```

Nothing looks derived from the answer. `blend` dominates, as expected since vl6 also fed its blend to the ranker. Then
come cooc and agreement between generators. **`album_count` is #4**: album overlap with the seeds is the strongest
playlist–song feature, as vl6 reported. `cos_last` (similarity to the last seed) is in the top 10, so order
carries signal, which is good for level 4.

## Observations / suggestions

1. **title_only got slightly worse** (0.0980 → 0.0960). With no seeds, most features are empty, and the ranker
   adds noise. CatBoost alone keeps 0.0977.
   - Cheap win: choose the model **per scenario** on Val-A. For example, keep the level-2 blend (or CatBoost) for
     title_only and the average elsewhere: about +0.0002 overall at current weights.
   - Alternatively, train a separate model for title_only.
2. **The largest gains are on seeded scenarios** (+0.0155 on title_10, half the score). The ranker is exploiting the
   bigger pool (POOL recall 0.41 against Recall@50 0.16 before). There is still a lot of headroom: Recall@50 0.166
   against POOL 0.407 on title_10.
3. **Fast on the Mac** (3.3 min). There is room for `max_neg` 200–300, more trees, or a second LightGBM seed.
4. **Pools are cooc_b = 2.0.** A level 2 re-run with the new preset (`cooc_b = 3.0`) followed by level 3 should add
   roughly the level-1 gain on seeded scenarios.

## Next on the run machine

level_4 (`run --level 4`, SASRec on MPS) is starting now.
