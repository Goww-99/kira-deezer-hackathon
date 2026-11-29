# Blend FINAL B + FINAL D + FINAL C-light — MacBook Pro M4 Pro (2026-11-29)

Code: `584b3f2`. No Air export (this Mac works alone).

## Command

```bash
caffeinate -i python -m deezer_apc blend --config configs/mac_m4pro.yaml \
  --inputs outputs/exports/ranks_mac_m4pro_final_20261129-065949.parquet \
           outputs/exports/ranks_mac_m4pro_final_20261129-082235.parquet \
           outputs/exports/ranks_mac_m4pro_20261129-084915.parquet
```

## Inputs (Val-B on its machine / recomputed here)

| input | run | Val-B |
|---|---|---|
| mac_m4pro_final | FINAL B | 0.1977 / 0.1977 |
| mac_m4pro_final_2 | FINAL D | 0.1974 / 0.1974 |
| mac_m4pro | FINAL C-light | 0.1971 / 0.1971 |

All agree (within 0.002).

## Weights

Global (on 2,501 Val-A choice playlists, 0.2004 there): `{final B: 0.5, final D: 0.5, C-light: 0.75}`.
Per-scenario weights: **none** (margin 0.002; best gains title_only +0.0011, title_1 +0.0006, first5 +0.0017,
first10 +0.0022 (just above, but kept global as printed), title_10 +0.0000, title_25rand +0.0020) — global everywhere.

## Val-B comparison

| model | overall | title_only | title_1 | first5 | first10 | title_10 | title_25rand |
|---|---|---|---|---|---|---|---|
| FINAL B | 0.1977 | 0.0996 | 0.1689 | 0.1971 | 0.1992 | 0.2012 | 0.3073 |
| FINAL D | 0.1974 | 0.0986 | 0.1694 | 0.1959 | 0.1994 | 0.2011 | 0.3063 |
| FINAL C-light | 0.1971 | 0.0988 | 0.1666 | 0.1951 | 0.2022 | 0.2006 | 0.3063 |
| blend (global weights) | 0.1980 | 0.0987 | 0.1688 | 0.1960 | 0.2002 | 0.2020 | 0.3078 |
| **blend** | **0.1980** | 0.0987 | 0.1688 | 0.1960 | 0.2002 | 0.2020 | 0.3078 |

**Blend on Val-B: SCORE 0.1980 | NDCG@50 0.2263 | Recall@50 0.1760** (4,999 playlists)

## VERDICT

`VERDICT: NOT better (0.1980 vs 0.1977, +0.0003; margin 0.001) -> keep the submission of level 5 5_ranker_plus of 2026-11-29 06:53:13` (FINAL B)

- Submission (not used, not uploaded): `outputs/submissions/submission_7_20261129-091805.csv` (submission OK, 350,000 rows)
- Pick rules: per-scenario = global (no per-scenario weights); the blend is +0.0003 over FINAL B, below the 0.001
  NEW BEST margin, so **FINAL B stays the pick**.
- Time 228 s (3 min 48 s), peak RSS 11.2 GB.

## Reading / next

The three inputs are too correlated (same features, two of them the same frames) for the blend to add much.
FINAL E (FINAL B's frames, LightGBM num_leaves 127 / lr 0.03 / min_child 100, CatBoost 2500 iterations) started
09:19 for a fourth, more different input; re-blend after it.
