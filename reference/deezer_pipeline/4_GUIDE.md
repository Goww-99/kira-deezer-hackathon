# Guide 4 · Sequence model notebook (`4_sequence_model.ipynb`)

Notebook 4 adds song-order information with SASRec, a small Transformer, used both as an extra scout and as
ranker features, then retrains the rankers and writes `submission_4.csv`. It is optional: keep its submission
only if Val-B beats notebook 3. A GPU is strongly recommended. Read `1_GUIDE.md` sections 1 and 7 first.

## 1. Why a sequence model

In 70% of test playlists we see the *first* tracks in order (`title_1`, `first5`, `first10`, `title_10`).
The 2018 winner's order-aware CNN got the largest weight in its blend, and Deezer uses a Transformer for playlist
continuation in production. The other scouts ignore order; SASRec does not.

## 2. Model (`deezer_lib/sasrec.py`)

- Vocabulary: tracks seen at least `min_count` times in training (capped at `max_vocab`); others are ignored.
- Input: up to `max_len` seed tracks; learned track + position embeddings; `layers` pre-norm Transformer blocks
  with a causal mask; output vector after the last seed.
- Training loss: sampled-softmax cross-entropy with `n_neg` shared random negatives per batch.
- `target="future"`: each position learns to predict a random *later* track (vl6 found next-track-only training
  over-focuses on the last song). `target="next"` = classic next-track prediction.
- Inference: `playlist_vectors` encodes all playlists in batches; `SASRecGen.score` = dot product with every
  track embedding → dense scores over all tracks (out-of-vocabulary tracks get the minimum).
- Title-only playlists get no SASRec score (None), so nothing changes for them.

## 3. Steps in the notebook

1. Config: `Config` + `SASRecConfig` (`max_hours` caps training time).
2. Load data, validation split, notebook 2's `generators.json` and `blend_weights.json`.
3. Train SASRec on `train_rest` (validation excluded).
4. Sanity check: SASRec alone vs popularity on Val-B.
5. Rebuild the notebook 2 pool with SASRec added as a scout; re-tune blend weights (start = notebook 2 weights +
   `sasrec: 0.3`).
6. Notebook 3 features (+ `s_sasrec`, `z_sasrec`, `r_sasrec`), train LightGBM (+ CatBoost), compare on Val-B,
   log `4_sequence` in `experiments.csv`.
7. Optionally retrain SASRec on all training playlists (`REFIT_FULL_SASREC`), refit scouts, build the test pool,
   predict, write `submission_4.csv`, save `cache/<tag>/sasrec.pt`.

## 4. Settings worth tuning (`SASRecConfig`)

| Setting | Default | Try | Effect |
|---|---|---|---|
| `epochs` | 5 | 3–20 | Main quality lever; watch the loss and the Val-B sanity check |
| `dim` | 128 | 64–256 | Model size |
| `layers`, `heads` | 2, 2 | 2–4, 2–4 | Depth |
| `max_len` | 50 | 25–100 | Test has at most 25 seeds; longer helps training context |
| `n_neg` | 2,048 | 512–8,192 | More negatives = closer to full softmax |
| `target` | "future" | "next" | Compare both on Val-B |
| `min_count` | 3 | 2–10 | Vocabulary size vs noise |
| `batch_size`, `lr` | 256, 1e-3 | 512–2,048, 5e-4–2e-3 | Larger batches on GPU |
| `max_hours` | 3.0 | | Safety cap on training time |
| `REFIT_FULL_SASREC` | True | False | False halves training time (test uses the validation-time model) |

## 5. Acceptance checks

- Sanity check: on seeded scenarios, SASRec alone should clearly beat popularity. If it does not, train longer
  (more epochs, GPU) before anything else.
- `candidate_recall` shows a non-trivial `sasrec` column and a `POOL` at least as high as notebook 2.
- Val-B score of the best model ≥ notebook 3's (`experiments.csv`). If lower, do not submit `submission_4.csv`.
- `submission_4.csv` passes the automatic checks.

## 6. Pitfalls

- **Time:** this notebook refits all scouts twice (validation and full) and trains SASRec once or twice.
  On CPU it is slow; plan it only with a GPU and at least 4–5 spare hours.
- **Random-order scenario:** `title_25rand` seeds are in random order; SASRec still runs on them, and the ranker
  learns (via `scenario_code`) how much to trust it there.
- **Vocabulary coverage:** rare tracks are outside the SASRec vocabulary; they can still come from the other scouts.
- **Memory on GPU:** reduce `batch_size` or `n_neg` if CUDA runs out of memory.

## 7. Good next tasks

1. Initialise SASRec track embeddings from Deezer's collaborative embeddings (project to `dim` with a linear
   layer, or set `dim` to the embedding size and copy) — Deezer's own framework initialises from matrix factorisation.
2. Add the title as an extra input token (title encoder vector projected to `dim`) for title + seeds scenarios.
3. Use gSASRec's generalised BCE loss instead of sampled softmax and compare on Val-B.
4. Save SASRec playlist vectors and add `cos(sasrec_vector, candidate)` features for the ranker.
