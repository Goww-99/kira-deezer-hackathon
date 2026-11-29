# Run report — level_5 ("level 3+") on real data (2026-11-28)

```
Commit: d4ceb2d (clean)   Machine: MacBook Pro M4 Pro, 24 GB   Preset: mac_m4pro
Command: caffeinate -i python -m deezer_apc run --level 5 --config configs/mac_m4pro.yaml
Result: OK   Time: 1 h 15 min 52 s   Peak RSS: 8.4 GB
Ranker settings in effect: lgbm_objective=rank_xendcg, per_scenario=true, CatBoost on, max_neg 100
```

## Result: Val-B 0.1937, best so far (+0.0118 over level 3/4, +6.5%)

```
  model                  overall    title_only       title_1        first5       first10      title_10  title_25rand
  blend                   0.1718        0.0988        0.1502        0.1731        0.1718        0.1733        0.2584
  LightGBM                0.1731        0.0960        0.1529        0.1740        0.1750        0.1747        0.2604
  CatBoost                0.1935        0.0970        0.1654        0.1933        0.1982        0.1963        0.3011
  LightGBM + CatBoost     0.1873        0.0965        0.1617        0.1859        0.1907        0.1896        0.2907
  per-scenario choice     0.1937        0.0988        0.1654        0.1933        0.1982        0.1963        0.3011
```

Per-scenario choice (made on Val-A): **CatBoost everywhere, blend for title_only**.
**Level 5: SCORE 0.1937** · NDCG@50 0.2211 · Recall@50 0.1724 (4,999 playlists, split `1af2c75a20`).

| Scenario | Level 3 | Level 4 | **Level 5** | Δ vs level 3 |
|---|---|---|---|---|
| title_only | 0.0960 | 0.0969 | 0.0988 | +0.0028 |
| title_1 | 0.1618 | 0.1607 | 0.1654 | +0.0036 |
| first5 | 0.1810 | 0.1805 | 0.1933 | +0.0123 |
| first10 | 0.1805 | 0.1819 | 0.1982 | +0.0177 |
| title_10 | 0.1842 | 0.1842 | **0.1963** | **+0.0121** |
| title_25rand | 0.2797 | 0.2810 | 0.3011 | +0.0214 |
| **overall** | **0.1819** | **0.1821** | **0.1937** | **+0.0118** |

Score history on Val-B: 0.1612 (L1) → 0.1671 (L2) → 0.1819 (L3) → 0.1821 (L4) → **0.1937 (L5)**.

## ⚠️ LightGBM found no signal: best iteration 1

`LightGBM: 3,450,504 training rows, best iteration 1 (11s)`. RUNNING.md says to report this.
- LightGBM alone scores 0.1731, barely above the level-5 blend (0.1718).
- Its feature importance is **88% `blend`**: a one-tree model that mostly copies the blend.
- Averaging it with CatBoost **hurts** (0.1873 against 0.1935), so it costs ~0.006 whenever the average is chosen.
  `per_scenario` avoided that here.
- CatBoost on the same rows is healthy: best iteration 794 (572 s). The training data carries signal; the issue is
  specific to LightGBM.

Likely suspect: the new `lgbm_objective: rank_xendcg` (d4ceb2d) together with level-5 early stopping. At level 3,
rank_xendcg worked: tune 3 0.1826, but that was on 457k rows with a different early-stopping set. Other things to
check: the early-stopping rows sampled once (5f8eebc) and their group sizes.
**`tune --level 5` (next on this machine) includes `lgbm_objective=lambdarank`, which will show directly whether
the objective is the cause.**

## Checks against RUNNING.md

| Check | Result |
|---|---|
| `ranker split <id>: 30,000 playlists` | ✅ `a270b3f5f8`, 3,450,504 sampled training rows |
| `rp3` column; POOL ≥ level 2 everywhere | ✅ 0.181 / 0.348 / **0.378** / **0.389** / **0.415** / **0.551**, above or equal to level 2 in every scenario (0.181 / 0.348 / 0.370 / 0.379 / 0.407 / 0.533) |
| Blend vs LightGBM per scenario, compared with levels 2/3 | ✅ table above. The level-5 blend alone is 0.1718 (level 2: 0.1671) thanks to RP3beta and the transductive seeds |
| Pair features in the top 25 | ✅ `same_album_last` #6, `co_share` #7, `co_max` #8, `lift_mean` #14 (of a weak LightGBM; CatBoost importance not printed) |
| Submission | ✅ `submission_5_20261128-201034.csv`: 350,000 rows (7,000 + 0 control), header = `example.csv`, `check-submission` OK. **Not uploaded** |

RP3beta alone: candidate recall 0.19 on title_10 and 0.29 on title_25rand. It is the third-strongest generator after
cooc and user-kNN, and `z_rp3` is #2 in LightGBM gain.

## Timings

| Stage | Time | RSS |
|---|---|---|
| Fit generators | 77 s | 5.1 GB |
| Validation pool + blend + features | 14 min | 1.8 GB at end |
| Ranker split (6 chunks × 5,000) | 39 min | 2.6 GB at end |
| Test refit + pool + features | 10.6 min | 3.0 GB |
| LightGBM (11 s) + CatBoost (572 s) | 9.7 min | 1.3 GB at end |

Saved features in `data/cache/mac_m4pro/level5/`: val 1.5 GB, train rows 0.5 GB, test 1.1 GB. tune 5 will reuse them.

## Next on the run machine

`tune --level 5` (includes lambdarank, bag 3, 127 leaves, CatBoost depth 8 / 2,000 iterations), then `tune --level 4`.
