# Guide 1 · Baseline notebook (`1_baseline.ipynb`)

You are working on a playlist-continuation hackathon (Deezer). This guide tells you what notebook 1 does,
what you may change, and how to check your work. Read it fully before editing.

## 1. The task in brief

- Input: 7,000 test playlists. Each shows some clues: a title, the first N tracks, or both (six scenarios below).
- Output: for each playlist, 50 distinct tracks ranked 1–50, never one of the tracks already given.
- Metric: harmonic mean of NDCG@50 and Recall@50, averaged over playlists.
- Submission: CSV `playlist_id,rank,track_id` (350,000 rows). `track_id` = Deezer `song_id`, kept as a string.

| Scenario key | Clues | Test playlists |
|---|---|---|
| `title_only` | title, no tracks | 702 |
| `title_1` | title + first track | 682 |
| `first5` | first 5 tracks, no title | 710 |
| `first10` | first 10 tracks, no title | 722 |
| `title_10` | title + first 10 tracks | 3,500 (half the score) |
| `title_25rand` | title + 25 random tracks | 684 |

## 2. What notebook 1 does

1. **Schema check** — prints the columns of train, test and metadata files.
2. **Load data** (`load_data`) — reads parquet with DuckDB, maps `song_id` strings to integer indices,
   normalises titles, dequantises embeddings (codes × scale, then L2-normalised). Cached in `cache/<tag>/data.pkl`.
3. **Validation split** (`get_validation`) — samples training playlists and cuts them like the test scenarios,
   in the same proportions. Columns: `playlist_id, scenario, title_n, seeds, hidden, part`.
   `part` A = tuning/training, B = measurement. Cached in `cache/<tag>/validation.pkl` and reused by notebooks 2–4.
4. **Scouts** — `pop` (popularity), `title` (tracks of training playlists with the same normalised title),
   `cooc` (tracks from playlists overlapping the seeds).
5. **Candidate pool** (`build_candidates`) — each scout's top `n_cand` tracks, union per playlist,
   one row per (playlist, track) with every scout's score in `s_<scout>`. `candidate_recall` shows coverage.
6. **Blend** — `add_zscores` standardises each scout's score inside a playlist; `apply_blend` sums them with the
   per-scenario `WEIGHTS` dict. Scored on Val-B with `evaluate_frame`, logged with `log_experiment`.
7. **Final fit** — scouts refitted on all training playlists, test pool built and blended,
   `fill_predictions` guarantees 50 valid tracks, `write_submission` writes and verifies `submission_1.csv`.

## 3. Files

| File | Role | Edit? |
|---|---|---|
| `1_baseline.ipynb` | orchestration, weights, config | Yes |
| `deezer_lib/common.py` | Config, loading, validation, metric, submission | Only with care (shared by all notebooks) |
| `deezer_lib/generators.py` | scouts, builder, blend | Yes, keep function signatures |

## 4. How to run

```bash
pip install -r requirements.txt
jupyter nbconvert --to notebook --execute 1_baseline.ipynb --output 1_baseline.out.ipynb
```

Run with `quick=True` first (sample of 200k training playlists, 4,000 validation playlists), then `quick=False`.

## 5. Settings worth tuning (in `Config` or the `WEIGHTS` cell)

| Setting | Default | Try | Effect |
|---|---|---|---|
| `cooc_a` | 0.5 | 0.3–1.0 | Higher = long playlists count less |
| `cooc_b` | 2.0 | 1.0–3.0 | Higher = playlists sharing many seeds dominate |
| `cooc_c` | 0.3 | 0.0–0.6 | Higher = fewer globally popular tracks |
| `n_cand` | 150 | 100–300 | Bigger pool = higher ceiling, more memory |
| `WEIGHTS[...]["title"]` | 0.3 | 0.1–1.0 | Title influence on seeded playlists |

Change one setting at a time and compare Val-B scores in `cache/<tag>/experiments.csv`.

## 6. Acceptance checks (must all pass)

- The notebook runs top to bottom without errors in quick and full mode.
- `write_submission` prints `OK ... 350,000 rows | 7,000 playlists` on the real data.
- A new line appears in `experiments.csv` with experiment `1_baseline`.
- Val-B `title_only` score is clearly above a pure-popularity ranking (check `evaluate_frame(cand_val, "s_pop", valB)`).

## 7. Do not

- Do not change `get_validation` or delete `validation.pkl` without re-running every notebook afterwards:
  all scores must be measured on the same playlists.
- Do not use validation playlists when fitting scouts for validation scoring (use `train_rest`).
- Do not convert IDs to integers in the CSV; keep `playlist_id` and `track_id` exactly as in the input files.
- Do not tune on the public leaderboard.

## 8. Good next tasks (in order)

1. Grid-search `cooc_a/b/c` on Val-A, confirm on Val-B, keep the best in `Config` defaults.
2. Use `tune_weights` (from notebook 2) on the three baseline scouts to replace the hand-set `WEIGHTS`.
3. Add recency weighting to `CoocGen` for ordered scenarios (seeds near the end count more), behind a config flag.
