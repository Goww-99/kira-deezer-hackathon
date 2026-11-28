# HANDOVER — Deezer Playlist Continuation (Unaite × Deezer Data Challenge)

You are the coding agent for this project. Read this whole file before writing any code.
It explains the task, the data, the target architecture, the build order, and the rules.
A tested prototype exists (`reference/deezer_pipeline/`); your job is to rebuild it as a clean,
readable, tested Python package and then improve it.

---

## 1. The task

- **Goal:** for each test playlist, recommend **50 distinct tracks, ranked 1–50**, that belong in it,
  **excluding the tracks already provided**.
- **Test set:** `playlists/test-input/playlists_test_input-000000000000.parquet` — 7,000 evaluated playlists
  (new downloads also contain **128 provenance control playlists**: predictions for them are optional and
  not scored; a CSV covering only the 7,000 is valid).
- **Metric:** harmonic mean of NDCG@50 and Recall@50, each averaged over playlists.
  Score is 0 if either is 0. Leaderboard rounds to 3 decimals.

  ```
  DCG@50_p  = Σ_{i=1..50} r_{p,i} / log2(i+1)
  IDCG@50_p = Σ_{i=1..min(50,|T_p|)} 1 / log2(i+1)
  NDCG@50_p = DCG@50_p / IDCG@50_p
  Recall@50_p = Σ_{i=1..50} r_{p,i} / |T_p|
  Score = 2·NDCG·Recall / (NDCG + Recall)      (on the averages)
  ```

- **Submission:** UTF-8 CSV, comma-separated, header `playlist_id,rank,track_id`, one row per prediction,
  50 rows per playlist (350,000 rows for the 7,000 playlists). `track_id` = `song_id` from the metadata.
  One upload per hour; the public leaderboard uses part of the test, the **final ranking uses the rest**.

### The six test scenarios

| Key | Clues given | Playlists | Share |
|---|---|---|---|
| `title_only` | title, no tracks | 702 | 10% |
| `title_1` | title + first track | 682 | 10% |
| `first5` | first 5 tracks, no title | 710 | 10% |
| `first10` | first 10 tracks, no title | 722 | 10% |
| `title_10` | title + first 10 tracks | 3,500 | **50%** |
| `title_25rand` | title + 25 tracks chosen at random | 684 | 10% |

Scenario detection for a test row: `(has_title, n_tracks)` → 0 → `title_only`; 1 → `title_1`; 5 → `first5`;
10 without title → `first10`; 10 with title → `title_10`; 25 → `title_25rand`; anything else → `other`
(likely control playlists).

---

## 2. The data (verified against the official challenge page)

All paths are relative to the data folder (`data/raw/` in this repo). **Read all shards of a dataset together
(glob `*`). Keep every ID as a string.**

### `playlists/train/playlists_train-*.parquet` (complete playlists)

| Column | Type | Notes |
|---|---|---|
| `playlist_id` | string | |
| `title` | string | |
| `nb_tracks` | int | **train only** |
| `nb_distinct_artists` | int | **train only** |
| `nb_distinct_albums` | int | **train only** |
| `nb_favorites` | int | **train only** — users who saved the playlist |
| `tracks` | array\<string\> | ordered track IDs |

⚠️ The four `nb_*` columns do **not** exist in the test input. Never use them as model features. They may be
used for analysis, filtering, or training-sample weighting only.

### `playlists/test-input/playlists_test_input-000000000000.parquet`

| Column | Type | Notes |
|---|---|---|
| `playlist_id` | string | use exactly as given in the CSV |
| `title` | string, nullable | present only in title scenarios |
| `tracks` | array\<string\>, nullable | ordered known tracks |

If an older export is used, keep only rows with non-null `playlist_id`.

### `tracks/tracks_metadata-*.parquet`

| Column | Type | Notes |
|---|---|---|
| `song_id` | string | join key (= track IDs in playlists) |
| `album_id` | string | use for album-overlap features |
| `artist_id` | string | **use this, not `artist_name`, for artist logic** |
| `lyrics_id` | string, optional | |
| `song_title`, `album_title`, `artist_name` | string | |
| `lyrics_extract` | string, optional | ≤ 500 chars; optional text signal |
| `popularity_rank` | int | ⚠️ **1 = least popular … 1,000,000 = most popular; 0 = unranked** |
| `collaborative_embedding` | array\<int8\>, optional | quantised |
| `collaborative_embedding_scale` | float32, optional | |

### `embeddings-audio/tracks_audio_embeddings-*.parquet` (optional download)

`song_id`, `audio_embedding` (array\<int8\>, optional), `audio_embedding_scale` (float32, optional).

### Embedding quantisation

Per track and per embedding: `scale = max(|x|) / 127`, codes = `round(x / scale)` in [−127, 127].
Reconstruct with `vector = codes × scale`. All-zero vector ⇒ scale 0. The organisers suggest keeping
`scale` as an extra feature (magnitude information) when vectors are L2-normalised.

### Download

```bash
python3 download-datasets.py --output data/raw              # enter the team code when prompted
python3 download-datasets.py --output data/raw --include-audio
python3 download-datasets.py --output data/raw --only test-input
```
Links/codes expire after 3 hours; rerun the same command to resume. Shards are ~340 MB each.
If an older layout was downloaded, use a fresh folder (otherwise rows are read twice).

### Official extras to fetch from the challenge site

Sample CSV, **Python evaluator**, XGBoost starter notebook. Put them in `reference/official/`.
**Our metric must reproduce the official evaluator exactly** (see milestone M2).

---

## 3. Approach (what we are building)

Two stages, as the 2018 Spotify RecSys Challenge winner (vl6) did, with modern models:

1. **Candidate generation (recall):** several "generators" each score every track for a playlist;
   keep each one's top-N; the union is the candidate pool (~300–800 tracks per playlist).
2. **Ranking (precision at the top):** features per (playlist, candidate) → LightGBM LambdaRank +
   CatBoost YetiRank, rank-averaged → top 50.

Four levels, each producing a submission:

| Level | Adds | Output |
|---|---|---|
| 1 Baseline | validation split, metric, popularity + exact title + co-occurrence, fixed blend | `submission_1.csv` |
| 2 Modern ensemble | EASE (SANSA optional), popularity-damped item/user kNN, embedding kNN (collab + audio), multilingual title encoder, artist; z-score blend tuned per scenario | `submission_2.csv` |
| 3 Learned ranker | ~50 features (scout ranks/z-scores, popularity, homogeneity, artist/album overlap, embedding cosines) + LightGBM + CatBoost | `submission_3.csv` |
| 4 Sequence model | SASRec Transformer (sampled-softmax CE, "future" target) as extra generator + features | `submission_4.csv` |

The prototype in `reference/deezer_pipeline/` implements all four and was executed end to end on synthetic
data. The team's plan documents are in `reference/docs/` (start with `01_final_summary.md`); background on the
2018 winners and modern models is in `04_spotify2018_and_modern_models.md`. Port its logic; do not copy its structure. Its per-level guides (`1_GUIDE.md`…`4_GUIDE.md`) describe
each level's details, tunables and acceptance checks — read them.

---

## 4. Target architecture (strict)

### 4.1 Repository layout

```
deezer-apc/
├── CLAUDE.md                     # short rules for the agent (points here)
├── HANDOVER.md                   # this file
├── README.md                     # how to install, run, reproduce
├── pyproject.toml                # package, dependencies, ruff, pytest config
├── .gitignore                    # data/, outputs/, .venv/, __pycache__/, *.ipynb_checkpoints
├── configs/
│   ├── base.yaml                 # every default, documented
│   ├── mac_m4pro.yaml            # 24 GB preset (main machine)
│   ├── laptop_tiny.yaml          # 8 GB preset (Windows dev laptop, smoke tests only)
│   └── colab_gpu.yaml            # T4 preset (sequence model training)
├── src/deezer_apc/
│   ├── __init__.py
│   ├── config.py                 # typed settings (dataclasses or pydantic), YAML loading + overrides
│   ├── logging_utils.py
│   ├── domain/                   # pure Python, NO I/O, NO heavy deps
│   │   ├── scenarios.py          # Scenario enum, test mix, scenario_of(has_title, n_tracks)
│   │   ├── types.py              # Query, PlaylistSample, column-name constants for candidate frames
│   │   └── text.py               # normalise_title()
│   ├── data/                     # I/O only
│   │   ├── schema.py             # expected columns + validation of raw files
│   │   ├── catalog.py            # song_id <-> int index, artist/album codes, popularity
│   │   ├── embeddings.py         # dequantise, normalise, keep scale
│   │   ├── loader.py             # load train/test/metadata via DuckDB (sampling in SQL)
│   │   └── cache.py              # save/load artefacts (parquet / npz / json)
│   ├── validation/
│   │   └── split.py              # frozen validation split mimicking the test (Val-A / Val-B)
│   ├── evaluation/
│   │   ├── metrics.py            # NDCG@50, Recall@50, score; frame-based fast version
│   │   └── reports.py            # per-scenario tables, experiment log
│   ├── candidates/
│   │   ├── base.py               # Generator protocol: prepare(queries), score(query) -> dense | None
│   │   ├── context.py            # playlist×track matrix and stats fitted on a set of playlists
│   │   ├── popularity.py
│   │   ├── titles.py             # exact title + title encoder
│   │   ├── cooccurrence.py
│   │   ├── knn.py                # item-kNN, user-kNN (vl6 popularity damping)
│   │   ├── ease.py               # EASE / SANSA
│   │   ├── embedding_knn.py      # collaborative + audio
│   │   ├── artist.py
│   │   ├── registry.py           # name -> generator factory
│   │   ├── builder.py            # candidate pool construction
│   │   └── blend.py              # z-scores, weighted blend, weight tuning
│   ├── features/
│   │   └── ranker_features.py
│   ├── ranking/
│   │   ├── sampling.py
│   │   ├── lgbm.py
│   │   ├── catboost_ranker.py
│   │   └── ensemble.py           # rank averaging
│   ├── sequence/
│   │   └── sasrec.py             # model, training, inference, save/load; device = cuda | mps | cpu
│   ├── submission/
│   │   └── writer.py             # fill to 50, write CSV, validate
│   ├── pipelines/                # orchestration only — compose the modules above
│   │   ├── level1_baseline.py
│   │   ├── level2_ensemble.py
│   │   ├── level3_ranker.py
│   │   └── level4_sequence.py
│   └── cli.py                    # `python -m deezer_apc <command>`
├── notebooks/                    # thin: call pipelines, display tables/plots, no business logic
│   ├── 00_eda.ipynb
│   ├── 1_baseline.ipynb … 4_sequence.ipynb
├── tests/
│   ├── conftest.py               # tiny synthetic dataset fixture (same schema as real data)
│   ├── test_scenarios.py
│   ├── test_embeddings.py
│   ├── test_split.py
│   ├── test_metrics.py           # matches the official evaluator
│   ├── test_generators.py
│   ├── test_builder.py
│   ├── test_features.py
│   ├── test_submission.py
│   └── test_pipelines_smoke.py   # each level runs end to end on the fixture
├── reference/                    # read-only
│   ├── deezer_pipeline/          # tested prototype: 4 notebooks, deezer_lib/, 1_GUIDE.md … 4_GUIDE.md
│   ├── docs/                     # team plan: final summary, 20-hour guide, models per step, Spotify 2018 research, team notes PDF
│   └── official/                 # challenge page (+ add: sample CSV, evaluator, starter notebook)
├── data/                         # gitignored
│   ├── raw/                      # downloaded parquet
│   └── cache/<profile>/          # artefacts per config profile
└── outputs/                      # gitignored
    ├── submissions/              # submission_<level>_<timestamp>.csv
    └── experiments.csv           # one row per run (the team score sheet)
```

### 4.2 Dependency rule (enforce it)

```
domain  ←  data, evaluation, validation  ←  candidates, features, ranking, sequence, submission  ←  pipelines  ←  cli, notebooks
```

- A module may import only from layers to its **left**. `domain/` imports nothing from the project.
- No I/O (files, network, DuckDB) outside `data/`, `submission/`, `evaluation/reports.py` and `sequence/sasrec.py` (model save/load).
- Notebooks and `cli.py` call `pipelines/` functions only; they never re-implement logic.
- Configuration flows in as a typed settings object; **no magic numbers** inside modules.

### 4.3 CLI (works the same on macOS, Windows, Colab)

```bash
python -m deezer_apc validate-data   --config configs/mac_m4pro.yaml
python -m deezer_apc build-split     --config configs/mac_m4pro.yaml
python -m deezer_apc run --level 1   --config configs/mac_m4pro.yaml   # writes outputs/submissions/...
python -m deezer_apc run --level 2   --config configs/mac_m4pro.yaml
python -m deezer_apc run --level 3   --config configs/mac_m4pro.yaml
python -m deezer_apc run --level 4   --config configs/colab_gpu.yaml
python -m deezer_apc check-submission outputs/submissions/submission_3_<ts>.csv
python -m deezer_apc evaluate --official outputs/submissions/... # optional: compare with official evaluator on validation
```
Allow config overrides on the command line, e.g. `--set candidates.n_cand=100`.

### 4.4 Coding standards

- Python 3.11+, type hints everywhere, docstrings on public functions (what, inputs, outputs, shapes).
- `ruff check` and `ruff format` clean; line length 110.
- Small functions (< ~50 lines), one responsibility each; one generator per file family.
- Deterministic: every random step takes a seed from the config.
- Logging via `logging_utils` (timestamps, durations, row counts, memory where relevant). No bare `print`
  outside notebooks/CLI output.
- Vectorised NumPy/SciPy/pandas; Python loops over playlists are acceptable only in the candidate builder
  and feature blocks, and must log progress.
- Memory-conscious dtypes: `int32` indices where safe, `float32` features, sparse CSR/CSC for playlist×track.
- Every artefact written to `data/cache/<profile>/` has a documented schema (in the producing module's docstring).

---

## 5. Non-negotiable rules

1. **IDs are strings** end to end; integer indices are internal only and mapped back when writing the CSV.
2. **Frozen validation split.** Built once per profile (`build-split`), saved, reused by every level.
   Never regenerate it mid-event; if the split changes, re-run all levels and mark old experiments invalid.
3. **No leakage.** Generators used to score validation playlists are fitted on training playlists that
   exclude all validation playlists. Features never use hidden tracks or labels.
4. **Train-only columns** (`nb_tracks`, `nb_distinct_artists`, `nb_distinct_albums`, `nb_favorites`) are
   never features.
5. **Decide with Val-B**, not the public leaderboard. Log every run to `outputs/experiments.csv`
   (timestamp, level, config profile, git commit, overall + per-scenario score, notes).
6. **Every submission is validated** before it is saved: header, 50 distinct tracks per playlist,
   no provided track, all `track_id` in metadata, all test `playlist_id` present.
7. **Change one thing at a time**; each improvement = one commit with its Val-B result in the message.
8. Do not modify `reference/`.

---

## 6. Corrections to apply when porting the prototype

| # | Prototype behaviour | Required behaviour |
|---|---|---|
| 1 | `popularity_rank` treated as "lower = more popular", missing filled with max | 1 = least, 1,000,000 = most popular; **0 = unranked → treat as least popular** (e.g. 0) and add an `is_unranked` flag |
| 2 | Artist codes from `artist_name` | Use `artist_id`; also load `album_id` and add album-overlap features (vl6's strongest group) |
| 3 | Loader reads the full train set, then samples | Sample inside DuckDB (deterministic hash on `playlist_id`), so the 8 GB laptop never loads everything |
| 4 | Device = CUDA or CPU | Device = CUDA → MPS (Apple Silicon) → CPU, configurable |
| 5 | SASRec can only be trained in the same process | Add `save()` / `load()` so it can be trained on Colab and used on the Mac |
| 6 | Embedding scale discarded | Keep `scale` per track as a feature (`emb_scale`, `aud_scale`) |
| 7 | Metric only self-tested | Unit test against the official evaluator on the sample CSV / synthetic cases |
| 8 | Control playlists not considered | Detect `other` scenario; predict them anyway (allowed) but exclude from any analysis |
| 9 | Pickle caches | Prefer parquet / npz / json (portable between Mac, Windows, Colab) |

---

## 7. Build order (milestones)

Work strictly in this order. A milestone is done only when its acceptance checks pass.

### M0 — Scaffold (≈ 1 h)
- Create the layout of §4.1, `pyproject.toml` (editable install `pip install -e ".[dev]"`), ruff + pytest config,
  `.gitignore`, `configs/base.yaml` and the three presets, `CLAUDE.md`.
- `tests/conftest.py`: synthetic dataset generator writing parquet files with the **exact real schema**
  (including `nb_*`, `album_id`, `artist_id`, `popularity_rank` with some zeros, quantised embeddings with scales,
  a test file with all six scenarios + a few `other` rows).
- ✅ `pytest -q` runs (even with few tests); `ruff check .` clean.

### M1 — Data layer
- `data/schema.py` validates the raw files (columns, types) and fails with a clear message.
- `data/catalog.py`, `data/embeddings.py`, `data/loader.py`, `data/cache.py` with corrections 1, 2, 3, 6, 9.
- `validate-data` CLI prints: row counts, number of tracks, playlist-length distribution, share of test tracks
  present in metadata, title coverage, scenario counts of the test file.
- ✅ Tests: dequantisation (code 64 × 0.02 = 1.28; zero vector), popularity mapping, scenario detection.

### M2 — Validation and metric
- `validation/split.py`: sample `n_val` training playlists, assign scenarios with the test mix, cut seeds
  (first-k or random-k), hidden = rest; `part` A/B alternating. Saved and frozen.
- `evaluation/metrics.py`: list-based and frame-based implementations; per-scenario report.
- ✅ Metric equals the official evaluator on hand-made cases and the sample CSV; split is reproducible from seed.

### M3 — Level 1 (baseline) → `submission_1`
- Generators: popularity, exact title, co-occurrence. Builder, z-score blend with fixed weights.
- `submission/writer.py` with fill-to-50 and validation.
- ✅ Pipeline runs on the fixture (smoke test) and on real data with `mac_m4pro`; valid CSV; experiment logged.

### M4 — Level 2 (modern ensemble) → `submission_2`
- Generators: title encoder (sentence-transformers multilingual, TF-IDF fallback), item/user kNN, EASE
  (SANSA optional), embedding kNN (collab, audio), artist. Candidate-recall report per generator/scenario.
- Blend weight tuning per scenario on Val-A (greedy, small grid), evaluated on Val-B.
- Saves candidate pools + context arrays for level 3.
- ✅ POOL recall ≥ level 1 for every scenario; Val-B score ≥ level 1.

### M5 — Level 3 (ranker) → `submission_3`
- Features (prototype list + album overlap + embedding scales + `is_unranked`).
- LightGBM LambdaRank, CatBoost YetiRank (optional), rank averaging; feature-importance report.
- ✅ Val-B beats level 2 blend; no feature derived from labels.

### M6 — Level 4 (sequence) → `submission_4`
- SASRec with save/load; train on Colab GPU or Mac MPS; use as generator + features; retrain rankers.
- ✅ SASRec alone clearly beats popularity on seeded scenarios; keep the level only if Val-B beats level 3.

### M7 — Finish
- README with exact reproduction steps per machine; notebooks updated to call pipelines;
  `experiments.csv` summary table in README.

---

## 8. Machines and presets

| Machine | Specs | Role | Preset |
|---|---|---|---|
| MacBook Pro M4 Pro | 16 cores, 24 GB RAM, Apple GPU (MPS) | **All full runs**, levels 1–3 (and 4 via MPS if needed) | `mac_m4pro.yaml` |
| Windows laptop (Acer Swift 3) | i5-1035G1, 4 cores, 8 GB RAM, Intel UHD, no CUDA | Coding with Claude Code, unit tests, tiny smoke runs only | `laptop_tiny.yaml` |
| Google Colab (free) | ~12 GB RAM, T4 GPU when available | Train SASRec (level 4), save weights, move to Mac | `colab_gpu.yaml` |
| MacBook Air | teammate | Score sheet, uploads, reviewing predictions | — |

Suggested preset values (put in YAML):

| Key | base | mac_m4pro | laptop_tiny | colab_gpu |
|---|---|---|---|---|
| `data.train_sample` | null | null (set 1,000,000 if train is much larger) | 30,000 | 500,000 |
| `validation.n_val` | 20,000 | 10,000 | 1,000 | 10,000 |
| `candidates.n_cand` | 150 | 100 | 50 | 100 |
| `candidates.ease_top` | 20,000 | 20,000 | 3,000 | 30,000 |
| `candidates.emb_top` | 300,000 | 300,000 | 100,000 | 300,000 |
| `candidates.title_model` | multilingual MiniLM | multilingual MiniLM | null (TF-IDF) | multilingual MiniLM |
| `data.use_audio` | true | true | false | true |
| `ranking.max_neg` | 150 | 100 | 50 | 100 |
| `ranking.use_catboost` | true | true (disable if > 20 min) | false | true |
| `sequence.device` | auto | mps | cpu | cuda |

Mac setup note: `brew install libomp` before installing LightGBM.

---

## 9. Expected results (how to judge progress)

Absolute scores cannot be predicted before seeing real data. Judge each level by its gain over the previous one
on Val-B:

- Level 1 must clearly beat popularity alone (check `title_only` especially).
- Level 2: small to clear gain, mostly on seeded scenarios (2018 winner: blend +≈5% over best single model).
- Level 3: largest single gain (2018 winner: ranker +≈3% over its blend; prototype on synthetic data: +7%).
- Level 4: small or none unless trained well on a GPU.

Sanity checks on the per-scenario table: `title_25rand` highest; `title_only` ≈ half of the 5–10-track
scenarios; `title_1` well above `title_only`; Val-B and leaderboard move in the same direction.

---

## 10. Definition of done (whole project)

- `pip install -e ".[dev]" && pytest -q && ruff check .` pass on macOS and Windows.
- `python -m deezer_apc run --level N --config <preset>` produces a validated submission for N = 1, 2, 3
  (and 4 where a GPU/MPS is available).
- Every run is in `outputs/experiments.csv` with commit hash and per-scenario scores.
- A newcomer can reproduce the best submission by following README only.

---

## 11. Working agreement with the team

- Ask before: changing the validation split, adding a heavy dependency, or deleting cached artefacts.
- After each milestone: report what changed, test results, Val-B per-scenario table, and memory/time on the
  machine used.
- Keep PRs/commits small and named `M<k>: <what>` or `exp: <what> (+0.00x Val-B)`.
