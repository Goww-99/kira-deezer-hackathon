# Guide 2 · Modern ensemble notebook (`2_modern_ensemble.ipynb`)

Notebook 2 builds the strongest candidate pool and a per-scenario tuned blend, writes `submission_2.csv`,
and saves the candidate pools that notebook 3 trains its ranker on. Read `1_GUIDE.md` sections 1 and 7 first
(task summary and rules); they apply here too.

## 1. Architecture

```
seeds + title ──► scouts (each scores ALL tracks) ──► top n_cand per scout ──► union = candidate pool
                                                                        │
                                   s_<scout> for every candidate ◄──────┘
                                                │
                       z-score inside playlist ─┴─► weighted sum per scenario = blend ──► top 50
```

| Scout (`name`) | Class | Idea | Notes |
|---|---|---|---|
| `pop` | `PopularityGen` | log popularity | always on, also the filler |
| `title` | `TitleExactGen` | same normalised title | sparse title × track counts |
| `title_enc` | `TitleEncoderGen` | similar title by meaning | sentence-transformers model; TF-IDF fallback |
| `cooc` | `CoocGen` | playlist overlap with seeds | `cooc_a/b/c` |
| `item_knn` | `ItemKNNGen` | vl6 item-item cosine × pop^-(1-β) | `item_knn_beta` (0.9) |
| `user_knn` | `UserKNNGen` | vl6 user-user cosine × pop^-(1-β) | `user_knn_beta` (0.6) |
| `ease` | `EASEGen` | EASE linear autoencoder | `ease_top`, `ease_lambda`; SANSA if `use_sansa` |
| `emb` / `audio` | `EmbKNNGen` | nearest tracks to the seed centroid | later seeds weigh more in ordered scenarios |
| `artist` | `ArtistGen` | popular tracks of seed artists | |

All scouts implement `score(q: Query) -> np.ndarray | None` (dense scores over every track index) and optionally
`prepare(queries)` for batch work. `positive_only=False` means the scout's scores can be negative (EASE).

## 2. Steps in the notebook

1. Config and `GENERATORS` list.
2. Load cached data and the shared validation split.
3. `Context` on `train_rest` (validation playlists excluded) → `make_generators`.
4. `build_candidates(..., with_labels=True)` on validation; `candidate_recall` table per scout and scenario.
5. `add_zscores` → `apply_blend` with `START` weights → `tune_weights` on Val-A (greedy, small grid,
   per scenario, max 3,000 playlists each) → score on Val-B → `log_experiment`.
6. Save `cand_val.parquet`, `ctx_val.npz`, `blend_weights.json`, `generators.json`.
7. Refit `Context` on all training playlists, build and blend the test pool, save `cand_test.parquet`, `ctx_full.npz`.
8. Write `submission_2.csv`.

## 3. Outputs used by later notebooks (do not rename)

| File in `cache/<tag>/` | Used by | Content |
|---|---|---|
| `cand_val.parquet` | 3 | validation pool: `playlist_id, item, s_*, label, z_*, blend` |
| `cand_test.parquet` | 3 | test pool: same without `label` |
| `ctx_val.npz` / `ctx_full.npz` | 3 | `pop`, `song_hom`, `song_hom_aud` arrays per track |
| `blend_weights.json` | 4 | `{scenario: {scout: weight}}` plus `default` |
| `generators.json` | 3, 4 | list of scout names actually used |

## 4. Settings worth tuning

| Setting | Default | Try | Effect / cost |
|---|---|---|---|
| `ease_top` | 20,000 | 40k–60k with a 24 GB+ GPU | More tracks reachable by EASE; memory grows with the square |
| `ease_lambda` | 500 | 100–2,000 | Regularisation of EASE |
| `use_sansa` | False | True | EASE-like model on all tracks; needs `pip install sansa` (API wrapped in try/except) |
| `item_knn_beta`, `user_knn_beta` | 0.9, 0.6 | 0.5–1.0 | Lower = stronger popularity damping |
| `n_cand` | 150 | 100–300 | Pool size; rows ≈ playlists × 300–800 |
| `title_model` | multilingual MiniLM | `intfloat/multilingual-e5-small`, None | None = TF-IDF |
| `title_k`, `title_min_sim` | 30, 0.35 | 10–50, 0.2–0.6 | How many similar titles are pooled |
| `emb_top` | 300,000 | 100k–1M | Tracks searchable by embedding kNN (speed vs reach) |

## 5. Acceptance checks

- Runs top to bottom in quick and full mode; `submission_2.csv` passes `write_submission` checks.
- `POOL` recall in the candidate table is higher than notebook 1's for every scenario.
- Tuned Val-B score ≥ notebook 1 Val-B score (see `experiments.csv`); if not, check the scouts' recall table first.
- The five cache files in section 3 exist after the run.

## 6. Performance notes

- Candidate building is a Python loop over playlists; on the real data expect roughly 10–40 ms per playlist
  (val 20,000 + test 7,000). Drop scouts that add nothing to `POOL` to save time.
- Memory: `cand_val` can reach 10–15 million rows. Lower `n_cand` or `n_val` if needed.
- EASE inverts an `ease_top × ease_top` matrix; on CPU keep it ≤ 20,000.

## 7. Do not

- Do not fit scouts on validation playlists when building `cand_val` (leakage makes notebook 3 look better than it is).
- Do not change the column naming convention (`s_<name>`, `z_<name>`, `blend`, `label`): notebooks 3 and 4 rely on it.
- Do not reorder rows of a pool frame before `add_features` in notebook 3: rows of one playlist must stay contiguous.

## 8. Good next tasks

1. Add "title words as pseudo-tracks" to EASE (append one column per frequent title token to X before fitting).
2. Add an ALS scout with the `implicit` library (GPU) and compare its column in `candidate_recall`.
3. Recency-weighted versions of `item_knn`/`cooc` for ordered scenarios (weight seed i by its position).
4. Tune `tune_weights` grid/rounds; check overfitting by comparing Val-A vs Val-B gains.
