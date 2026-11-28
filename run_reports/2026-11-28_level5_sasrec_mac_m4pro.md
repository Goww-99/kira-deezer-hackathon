# Run report — level 5 + SASRec features on real data (2026-11-28)

```
Commit: 65edf7e (clean)   Machine: MacBook Pro M4 Pro, 24 GB   Preset: mac_m4pro
Command: caffeinate -i python -m deezer_apc run --level 5 --config configs/mac_m4pro.yaml   (no --set)
Result: OK   Time: 51 min 36 s (22:53:16 → 23:44:52)   Peak RSS: 6.9 GB
Settings in effect: sequence.epochs 10, plus.sasrec_features true, lgbm_objective lambdarank, per_scenario true
```

## Checks requested

| Check | Result |
|---|---|
| No "saved feature frames ... do not match" | ✅ Log says `level 5: reusing saved feature frames (only the ranker is retrained)`. No mismatch or rebuild line. |
| `SASRec epoch k/10`, loss ends around 2.8 | ✅ 10/10 epochs on mps, 36 min, **final loss 2.827** |
| `SASRec level-5 features: xx.x% of ... rows scored` | ✅ validation frame **72.0%** of 10,829,318 rows · training rows **70.3%** of 3,450,504 · test frame 71.8% of 7,658,235 |
| LightGBM best iteration well above 1 | ✅ **307** (lambdarank) |

SASRec training:
- 927,285 sequences (training minus validation and ranker split), vocabulary 500,000, 1,812 steps × 10 epochs.
- Loss per epoch: 7.04 · 6.27 · 5.12 · 4.12 · 3.61 · 3.32 · 3.12 · 2.97 · 2.87 · **2.83**.
- Saved as `level5/sasrec_plus_19e45701.pt`.

## Val-B comparison (4,999 playlists, split `1af2c75a20`)

```
  model                  overall    title_only       title_1        first5       first10      title_10  title_25rand
  blend                   0.1718        0.0988        0.1502        0.1731        0.1718        0.1733        0.2584
  LightGBM                0.1943        0.0962        0.1659        0.1938        0.1990        0.1975        0.3018
  CatBoost                0.1947        0.0974        0.1664        0.1947        0.1994        0.1972        0.3045
  LightGBM + CatBoost     0.1949        0.0971        0.1665        0.1938        0.1994        0.1979        0.3035
  per-scenario choice     0.1951        0.0974        0.1665        0.1947        0.1994        0.1979        0.3045
```

Per-scenario choice (made on Val-A):
- CatBoost for title_only, first5, title_25rand and default;
- LightGBM + CatBoost for title_1, first10 and title_10.

**Level 5 + SASRec (per-scenario choice): SCORE 0.1951** · NDCG@50 0.2222 · Recall@50 0.1739.

### Against level 5 (0.1937; 0.1938 with lambdarank in tune 5)

| Scenario | Level 5 (18:55 run) | Level 5 + SASRec | Δ |
|---|---|---|---|
| title_only | 0.0988 | 0.0974 | −0.0014 |
| title_1 | 0.1654 | 0.1665 | +0.0011 |
| first5 | 0.1933 | 0.1947 | +0.0014 |
| first10 | 0.1982 | 0.1994 | +0.0012 |
| title_10 | 0.1963 | 0.1979 | +0.0016 |
| title_25rand | 0.3011 | 0.3045 | +0.0034 |
| **overall** | **0.1937** | **0.1951** | **+0.0014** |

Per model, against the 18:55 run:

| Model | 18:55 run | This run | Δ |
|---|---|---|---|
| LightGBM | 0.1731 (rank_xendcg; 0.1932 with lambdarank in tune 5) | **0.1943** | |
| CatBoost | 0.1935 | 0.1947 | +0.0012 |
| LGBM + Cat | 0.1873 (0.1937 with lambdarank) | 0.1949 | |

The blend is unchanged (0.1718): SASRec only feeds the rankers.

## Ranker best iterations

| Ranker | Best iteration | Time |
|---|---|---|
| LightGBM (lambdarank) | **307** | 68 s |
| CatBoost (depth 6) | **889** | 679 s |

## Feature importance (LightGBM, share of gain): top 10

```
 1 blend          0.550
 2 z_user_knn     0.049
 3 s_sasrec       0.029   ← SASRec dot score
 4 z_cooc         0.027
 5 n_gens_top50   0.027
 6 album_count    0.025
 7 r_rp3          0.020
 8 best_rank      0.019
 9 c_sasrec       0.013   ← SASRec cosine
10 fit            0.013
```

**`s_sasrec` is #3 and `c_sasrec` is #9.** Both SASRec features are used heavily; together they hold 4.2% of the gain,
more than any single generator except user-kNN. Pair features remain in the top 25: `same_album_last` #11,
`same_artist_last` #14, `co_last` #23, `co_share` #24.

## Submission

`submission: outputs/submissions/submission_5_20261128-234419.csv | 350,000 rows | 7,000 evaluated + 0 control playlists`
- `check-submission` OK;
- header byte-identical to the organisers' `example.csv`;
- **not uploaded**.

## Verdict

- **+0.0014 over 0.1937, and +0.0013 over 0.1938 (lambdarank). That is below the ~+0.002 bar**, so by the agreed rule
  this `submission_5` is *not* worth switching to. `submission_level5.csv` (0.1937) stays the reference file. The team
  decides.
- The direction is consistent, though. Every seeded scenario improves: +0.0011 to +0.0034; title_10 +0.0016.
  The only loss is **title_only (−0.0014)**: the per-scenario choice picked CatBoost there instead of the blend
  (0.0988), which it chose last time. With the blend forced for title_only, the overall would be ~+0.0017.
- LightGBM is now healthy (iteration 307, 0.1943 alone), so the average is again useful (0.1949).

Nothing else was run after this, as instructed. The run machine is idle.
