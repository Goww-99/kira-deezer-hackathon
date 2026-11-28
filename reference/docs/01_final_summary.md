# Deezer Challenge — Final Summary

## The goal

Deezer gives us 7,000 half-finished playlists; for each one we submit 50 songs that belong in it, best first. Half of the test playlists show the title and the first 10 songs, so that scenario decides most of the score.

- **Score** = harmonic mean of NDCG@50 (are the right songs near the top?) and Recall@50 (did we find them at all?). Both must be good.
- **Submission** = `playlist_id, rank, track_id`, 350,000 rows, 50 distinct songs per playlist, none of the songs already given.
- **Our approach** = two stages, like the 2018 Spotify winner: several models gather a few hundred candidate songs per playlist, then a learned ranker orders them.

## The four steps

Each step is one notebook, builds on the previous one, and ends with its own submission file.

| Step | Notebook | What it adds | Ready by | Output |
| --- | --- | --- | --- | --- |
| 1 | `1_baseline` | Practice test (validation), metric, popularity + title match + co-occurrence | Hour 4 | `submission_1.csv` |
| 2 | `2_modern_ensemble` | EASE, damped kNN, Deezer-embedding kNN, multilingual title model, blend tuned per scenario | Hour 10 | `submission_2.csv` + candidate pools for step 3 |
| 3 | `3_learned_ranker` | ~50 features, LightGBM + CatBoost rankers, averaged | Hour 15 | `submission_3.csv` |
| 4 | `4_sequence_model` (optional, GPU) | SASRec Transformer that reads song order; rankers retrained | Hour 18 | `submission_4.csv` |

Steps 1–3 are the core plan. Step 4 is only worth starting with a GPU and 4–5 hours to spare.

## Expected score after each step

Nobody can predict our absolute score before seeing Deezer's data, so judge each step by how much it improves on the previous one. Every step should raise the Val-B score; the learned ranker usually gives the biggest jump.

| Step | Expected change | Evidence | Our test run (synthetic data, Val-B) |
| --- | --- | --- | --- |
| 1. Baseline | Sets the reference; must clearly beat popularity alone | — | 0.470 |
| 2. Modern ensemble | Small to clear gain, mostly on playlists with seed songs | 2018 winner: blend +0.018 NDCG (about +5%) over its best single model | 0.477 (+1.5%) |
| 3. Learned ranker | Largest single gain | 2018 winner: ranker +0.012 NDCG (about +3%) over its blend | 0.511 (+7%) |
| 4. Sequence model | Small, or none unless well trained on a GPU | 2018 winner's order model got the largest blend weight | 0.511 (no change after 2 short CPU epochs) |

The synthetic numbers only prove the code works; real scores will differ.

**Sanity checks on the real per-scenario table**

- `title_25rand` should be the best scenario by a clear margin.
- `title_only` should be roughly half of the 5–10-song scenarios; much lower means the title model needs work.
- Adding one song to a title (`title_1` vs `title_only`) should give a big jump.
- Val-B and the public leaderboard should move in the same direction. If they don't, suspect the validation set before the model.

## Workflow

The loop for every step is the same: run on a sample, run for real, compare on Val-B, upload only if it improved.

1. **Hour 0–1 · Setup.** Install requirements, download the data with `--include-audio`.
2. **Hour 1–4 · Step 1.** Run the baseline with `quick=True`, fix any column-name issue, then the full run. Upload `submission_1.csv`.
3. **Hour 4–10 · Step 2.** Modern ensemble (quick, then full). Check the candidate-recall table, upload `submission_2.csv` if Val-B improved.
4. **Hour 10–15 · Step 3.** Learned ranker with the same `quick` setting as step 2. Upload `submission_3.csv` if it beats the blend on Val-B.
5. **Hour 15–18 · Step 4 or tuning.** With a GPU and time: sequence model. Otherwise tune steps 2–3 on the weakest scenario.
6. **Hour 18 · Stop building.** Upload the best file by Val-B score; keep a copy.
7. **Hour 18–20 · Buffer.** Re-check the final file, save code and notes, prepare the presentation.

**After every run:** write the leaderboard score next to the Val-B score in the experiments log.

**Rules:** change one thing at a time; never delete the validation split mid-event; decide with Val-B, not the public leaderboard.

## Files and where to look (prototype)

| Need | Look at |
| --- | --- |
| Run a step | `1_baseline.ipynb` … `4_sequence_model.ipynb` (settings in the first code cell) |
| Give a step to a coding agent | `1_GUIDE.md` … `4_GUIDE.md` + the code |
| Change shared code once | `deezer_lib/` (data and metric: `common.py`, models: `generators.py`, features: `features.py`, rankers: `ranking.py`, Transformer: `sasrec.py`) |
| Score history | `cache/quick/experiments.csv` or `cache/full/experiments.csv` |
| Out of memory | Lower `n_cand`, `n_val`, `max_neg` or `ease_top` in `Config` |
| CatBoost too slow on CPU | `USE_CATBOOST = False` in notebooks 3–4 |
| Title model fails to download | Runs anyway with a simpler text matcher; check internet access |
