# Guide 3 · Learned ranker notebook (`3_learned_ranker.ipynb`)

Notebook 3 reorders notebook 2's candidate pools with learned rankers (LightGBM LambdaRank and CatBoost YetiRank)
and writes `submission_3.csv`. It does not build candidates: it needs notebook 2's cache files from the same
`quick` mode. Read `1_GUIDE.md` sections 1 and 7 first.

## 1. Data flow

```
cache/<tag>/cand_val.parquet ──► add_features(ctx_val) ──► Val-A rows (sampled) ──► train LightGBM / CatBoost
                                                     └──► Val-B rows ──► early stopping + comparison
cache/<tag>/cand_test.parquet ─► add_features(ctx_full) ─► predict ─► rank-average ─► top 50 ─► submission_3.csv
```

Validation features use the context fitted *without* validation playlists (`ctx_val.npz`); test features use the
context fitted on all training playlists (`ctx_full.npz`). This mirrors how the scouts were fitted in notebook 2.

## 2. Features (`deezer_lib/features.py`)

| Group | Columns | Meaning |
|---|---|---|
| Scout scores | `s_<scout>`, `z_<scout>`, `r_<scout>`, `blend` | raw score, z-score and rank inside the playlist; notebook 2 blend |
| Scout agreement | `n_gens_top50`, `best_rank` | how many scouts put the track in their top 50; best rank among scouts |
| Track | `pop_train`, `pop_meta`, `song_hom`, `song_hom_aud` | popularity; how consistent the playlists containing the track are |
| Playlist | `n_seeds`, `has_title`, `scenario_code`, `plist_hom`, `plist_pop`, `aud_plist_hom` | size, scenario, how coherent the seeds are |
| Playlist–song | `artist_share`, `artist_count`, `cos_mean`, `cos_max`, `cos_last`, `fit`, `aud_cos_*` | artist overlap with seeds, embedding similarity to seeds, similarity minus playlist coherence |

`feature_columns(frame)` returns every column except ids, labels, `part` and `scenario`.

## 3. Training details (`deezer_lib/ranking.py`)

- `sample_for_training`: all positives + up to `max_neg` random negatives per playlist; playlists without any
  positive are dropped. Only Val-A rows are used for training.
- `train_lgbm`: LambdaRank, NDCG@50 on Val-B for early stopping (100 rounds patience), 63 leaves, lr 0.05.
- `train_catboost`: YetiRank, NDCG:top=50, depth 8, GPU if PyTorch sees CUDA. Returns None if catboost is missing.
- `rank_average`: averages within-playlist ranks of several score columns (robust to scale differences).
- The best of {blend, LightGBM, CatBoost, average} on Val-B is used for the test predictions.

## 4. Settings worth tuning

| Setting | Where | Try | Note |
|---|---|---|---|
| `max_neg` | `Config` | 50–300 | More negatives = better ranking, more memory/time |
| LightGBM params | `train_lgbm(..., **params)` | `num_leaves` 31–255, `learning_rate` 0.02–0.1, `objective="rank_xendcg"` | pass as keyword arguments |
| CatBoost params | `train_catboost(..., **params)` | `depth` 6–10, `iterations`, `learning_rate` | CPU is slow on millions of rows; use GPU or lower `iterations` |
| `USE_CATBOOST` | notebook config cell | False to save time | |

## 5. Acceptance checks

- Runs top to bottom; `submission_3.csv` passes the automatic checks.
- On Val-B the chosen model beats `notebook 2 blend` (printed table). In tests on synthetic data the gain was
  about +0.03 score; on real data a smaller gain is still worth keeping.
- `experiments.csv` gets a `3_ranker` line.
- Feature importance is not dominated by one leaky-looking column (e.g. something derived from `label`).

## 6. Pitfalls

- **Leakage:** never compute features from `label` or from the hidden tracks. Everything must be computable for
  a test playlist.
- **Row order:** `add_features` assumes rows of one playlist are contiguous (as produced by `build_candidates`).
  Do not shuffle before calling it; `sample_for_training` sorts by playlist afterwards, which is fine.
- **Mismatch between quick and full caches:** notebook 3 must use the same `quick` value as notebook 2.
- **Val-B is also used for early stopping**, so the Val-B score is slightly optimistic. For a stricter check,
  carve a third split out of Val-A for early stopping.
- The notebook 2 `blend` (tuned on Val-A) is used as a feature; this is how vl6 did it, but if Val-B gains look
  too good, retrain without `blend` to compare.

## 7. Good next tasks

1. Add title–track features: frequency of the track among playlists with a similar title (already in `s_title`,
   try a smoothed or log version), title-encoder similarity of the playlist title to titles containing the track.
2. Add "position" features for ordered scenarios: similarity of the candidate to the last 3 seeds vs the first 3.
3. K-fold the ranker over all validation playlists (train on A+B in folds) for the final model.
4. Train 3–5 LightGBM models with different seeds and rank-average them.
