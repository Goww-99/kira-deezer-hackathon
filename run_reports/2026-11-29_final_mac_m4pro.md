# Run report — FINAL RUN on the M4 Pro (2026-11-29, step 3 of 3)

**Status: DONE.**
- Result: `VERDICT: NOT better (0.1950 vs 0.1951, -0.0001; margin 0.001) -> keep the submission of level 5 5_ranker_plus of 2026-11-28 23:43:29`.
- Run: 01:27:36 → 04:41:44 (3 h 14 min), peak RSS 10.6 GB, exit 0.
- The command section below was written and pushed before the start (fb62074).

## Command

```bash
caffeinate -i python -m deezer_apc run --level 5 --config configs/mac_m4pro.yaml \
  --set plus.tag=_final \
  --set "plus.generators=[pop, title, title_enc, cooc, item_knn, user_knn, ease, emb, audio, artist, rp3, svd]" \
  --set plus.ranker_playlists=45000 \
  --set ranking.lgbm_bag=3 --set ranking.catboost_bag=2 \
  --set "ranking.zoo=[{lgbm_truncation_level: 200}, {catboost_loss: QuerySoftMax}]" \
  --set data.audio_center=true
```

Commit `186bf49` (code = e2671f8). All overrides were checked with `load_settings` before starting:
- zoo parsed as two dicts;
- audio_dim 128, n_cand 200;
- preset values in effect: `sasrec_features` true, `epochs` 10, `lambdarank`, `per_scenario` true.

## Why each part (rules in RUNNING.md "FINAL RUN on the M4 Pro")

| Part | Rule | Evidence | Decision |
|---|---|---|---|
| `ranking.zoo` | 2 best tune-5 variants by Recall with overall ≥ current − 0.0005 (0.1952 − 0.0005 = 0.1947) | tune 5 recall (`2026-11-29_tune5_recall_mac_m4pro.md`): `lgbm_truncation_level=200` Recall **0.1742** / overall 0.1953; `catboost_loss=QuerySoftMax` Recall **0.1742** / 0.1952. Next: truncation 100 0.1741, RecallAt 0.1740, PairLogit 0.1739 | `[{lgbm_truncation_level: 200}, {catboost_loss: QuerySoftMax}]` |
| `data.audio_center=true` | fix beats "pipeline now" by ≥ 0.03 overlap@50 at dim 128 | audio study: 0.983 against 0.916 (**+0.067**) | **added** |
| `data.audio_dim=256` | centred 256 beats centred 128 by ≥ 0.03 | 0.986 against 0.983 (+0.003) | not added (128) |
| `candidates.n_cand=250` | best tune-5 variant R@200 ≥ 0.8 × pool | truncation 100: R@200 0.3071 against 0.8 × 0.3905 = 0.3124 (0.786 × pool) | not added (200) |
| base (always) | `plus.tag=_final`, generators incl. `svd`, 45k ranker playlists, LightGBM × 3, CatBoost × 2 | RUNNING.md | as given |

**Expected:** ~3.5–4.5 h, plus ~15–25 min for the dataset re-read with `audio_center`. Peak RAM ~10–14 GB. If swap grows:
Ctrl+C, add `--set plus.chunk_playlists=2500`, restart.

Reference to beat: level 5 + SASRec, Val-B **0.1951**. The VERDICT gate needs > +0.001 over the best earlier
level-5/6 row in `outputs/experiments.csv`.

## Results

```
Result: OK (exit 0)   Time: 3 h 14 min 8 s (01:27:36 → 04:41:44)   Peak RSS: 10.6 GB
```

### Checks

| Check | Result |
|---|---|
| `ranker split …: 45,000 playlists` | ✅ `ranker split e68383af1a: 45,000 playlists`, **5,221,995** sampled training rows (previous level 5: 3.45M) |
| `svd` column in candidate recall | ✅ (table below) |
| `zoo0` / `zoo1` / `all models` in the Val-B table | ✅ |
| `model zoo:` lines | ✅ `zoo0: lgbm_truncation_level=200` · `zoo1: catboost_loss=QuerySoftMax` |
| VERDICT line | ✅ **NOT better** (below) |
| Memory | No real pressure. Swap was stale from earlier runs and shrank during the run; system free memory ≥ 26%. `chunk_playlists=2500` was not needed |

### Stage timings

| Stage | Time | Notes |
|---|---|---|
| Dataset re-read (`audio_center=true`) | 149 s | audio projected 1024 → 128 *centred*, fitted on 168,724 tracks |
| Fit generators (incl. svd) | 133 s | peak RSS 9.2 GB briefly |
| Validation pool + blend + features | 16 min | blend tuned on Val-A half 1 |
| Ranker split, 9 × 5,000 | 60 min | |
| Test refit + pool + features | 12 min | |
| SASRec, 10 epochs | 33 min | final loss 2.816; SASRec features 73.5% val / 71.5% train / 73.3% test rows |
| Rankers | 62 min | LightGBM × 3: best iterations 449 / 424 / 426 · CatBoost × 2: 981 / **999** (hit the 1,000 cap) · zoo0 LightGBM truncation 200: 511 · zoo1 CatBoost QuerySoftMax |
| Prediction + submission | 3 min | |

### Candidate recall (validation)

```
                 pop   title  title_enc    cooc  item_knn  user_knn    ease     emb   audio  artist     rp3     svd    POOL
title_only    0.0097  0.1500     0.1233  0.0000    0.0000    0.0000  0.0000  0.0000  0.0000  0.0000  0.0000  0.0000  0.1795
title_1       0.0094  0.1446     0.1236  0.2164    0.1336    0.1883  0.0624  0.0890  0.0205  0.0539  0.1548  0.1049  0.3567
first5        0.0093  0.0000     0.0000  0.2763    0.1981    0.2615  0.1212  0.1170  0.0275  0.0948  0.1968  0.1421  0.3924
first10       0.0084  0.0000     0.0000  0.2715    0.2025    0.2593  0.1184  0.1100  0.0263  0.1027  0.1880  0.1267  0.3979
title_10      0.0081  0.1417     0.1138  0.2715    0.2070    0.2605  0.1276  0.1104  0.0278  0.1043  0.1909  0.1337  0.4213
title_25rand  0.0096  0.1441     0.1180  0.3735    0.3294    0.3407  0.1892  0.1369  0.0320  0.2061  0.2860  0.1698  0.5535
```

**POOL is up** against the previous level 5 (0.181 / 0.348 / 0.378 / 0.389 / 0.415 / 0.551):
- title_1 +0.009, first5 +0.014, first10 +0.009, title_10 +0.007;
- title_only ~ unchanged.

The gain comes mostly from `svd`. Centred audio alone is still small (0.02–0.03).

### Val-B comparison (4,999 playlists, split `1af2c75a20`)

```
  model                  overall    title_only       title_1        first5       first10      title_10  title_25rand
  blend                   0.1707        0.0996        0.1510        0.1712        0.1655        0.1731        0.2558
  LightGBM                0.1942        0.0989        0.1667        0.1948        0.1950        0.1972        0.3016
  CatBoost                0.1945        0.0994        0.1663        0.1946        0.1938        0.1979        0.3031
  LightGBM + CatBoost     0.1947        0.0991        0.1674        0.1948        0.1947        0.1980        0.3026
  zoo0                    0.1938        0.0979        0.1663        0.1941        0.1956        0.1969        0.3009
  zoo1                    0.1930        0.0992        0.1656        0.1935        0.1951        0.1957        0.2989
  all models              0.1950        0.0996        0.1679        0.1955        0.1959        0.1979        0.3034
  per-scenario choice     0.1943        0.0996        0.1663        0.1946        0.1947        0.1972        0.3034
```

**Chosen model: `all models`. SCORE 0.1950 · NDCG@50 0.2226 · Recall@50 0.1735.**

```
  scenario         score    ndcg  recall  playlists
  title_only      0.0996  0.1182  0.0860        501
  title_1         0.1679  0.2030  0.1431        487
  first5          0.1955  0.2261  0.1722        507
  first10         0.1959  0.2209  0.1759        516
  title_10        0.1979  0.2225  0.1778      2,500
  title_25rand    0.3034  0.3448  0.2709        488
```

### Per-scenario choice (made on 2,501 held-out Val-A playlists)

```
{'default': 'all models', 'title_10': 'LightGBM', 'title_only': 'blend', 'title_25rand': 'all models',
 'first5': 'CatBoost', 'first10': 'LightGBM + CatBoost', 'title_1': 'zoo0'}
```

The per-scenario choice scored 0.1943 on Val-B, below the single `all models` ensemble (0.1950). The per-scenario
picks made on 2.5k Val-A playlists did not transfer, so the run used `all models` for everything.

### VERDICT

```
VERDICT: NOT better (0.1950 vs 0.1951, -0.0001; margin 0.001) -> keep the submission of level 5 5_ranker_plus of 2026-11-28 23:43:29
```

`submission: outputs/submissions/submission_5_20261129-044110.csv | 350,000 rows | 7,000 evaluated + 0 control playlists`.
`check-submission` OK; header = `example.csv`. **Not a candidate (verdict NOT better); not uploaded.**

### LightGBM feature importance (top 10, share of gain)

```
blend 0.349 · n_gens_top50 0.141 · z_cooc 0.072 · z_user_knn 0.049 · s_sasrec 0.038 · best_rank 0.030 ·
album_count 0.028 · r_rp3 0.023 · fit 0.016 · album_share 0.014
```

`c_sasrec` is #15. No svd column reaches the top 25, although `n_gens_top50` (#2) counts it.

## Reading

1. **More pool did not turn into more score.** POOL recall rose on every seeded scenario (title_10 0.415 → 0.421, first5
   0.378 → 0.392). The ranker training set grew 1.5× (5.22M rows). Yet Val-B is flat: 0.1950 against 0.1951.
   - Per model: LightGBM 0.1942 (was 0.1943), CatBoost 0.1945 (was 0.1947), average 0.1947 (was 0.1949).
   - Recall@50 is 0.1735, against 0.1739 before.
   - The ranker sits at the same ceiling with these features. The extra candidates (svd ranks) land below rank 50.
2. **The zoo variants are weaker alone** (zoo0 0.1938, zoo1 0.1930). Only the full average adds a little (0.1950 against
   0.1947 for LightGBM + CatBoost).
3. **CatBoost bag 2 hit the 1,000-iteration cap** (999). With 5.2M rows a higher cap might help CatBoost slightly. In tune 5 it
   stopped at 794–987 on 3.45M rows.
4. **The per-scenario choice did not generalise** this time (0.1943 against 0.1950). The previous run's choice gained +0.0002;
   on 2.5k held-out playlists the picks look noisy.
5. Best file unchanged: **`submission_level5_sasrec.csv` / `submission_5_20261128-234419.csv` (Val-B 0.1951)**, per the
   VERDICT.

Noted on the branch: `f6d1044` (FINAL B: hard negatives, LightGBM binary in the zoo, rank export + `blend` command) landed
during this run. It was not run; nothing else is running on the M4 Pro.
