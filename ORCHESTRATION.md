# ORCHESTRATION.md — running the pipeline on two Macs

How Team Kira ran the pipeline on real data: code written on a dev laptop, **two run machines** working in parallel,
and every run reported back through git. This file replaces the former `RUNNING.md` (MacBook Pro) and
`AIR_RUN.md` (MacBook Air): **Part A** and **Part B** below are those guides, unchanged in substance.

## The setup

| | MacBook Pro M4 Pro (**main run machine**) | MacBook Air (**parallel experiments**) |
|---|---|---|
| Branch | `Kartikeya` | `Kartikeya_2` |
| Preset | `configs/mac_m4pro.yaml` | `configs/mac_air.yaml` |
| RAM | 24 GB | 16 GB |
| Ranker training split | 30k → 45k playlists | 15k → 25k playlists |
| Role | levels 1–5, tuning, the FINAL runs, blends, final submission | independent level 5/6 runs, album injection, recall battle |
| Guide | [Part A](#part-a--macbook-pro-m4-pro-main-run-machine) | [Part B](#part-b--macbook-air-parallel-experiments) |

```mermaid
flowchart LR
    DEV["dev laptop<br/>writes code + tests<br/>(synthetic data)"] -- push --> K["branch Kartikeya"] & K2["branch Kartikeya_2"]
    K -- pull --> PRO["MacBook Pro M4 Pro<br/>run · check · report"]
    K2 -- pull --> AIR["MacBook Air<br/>run · check · report"]
    PRO -- "run_reports/*.md" --> K
    AIR -- "run_reports/*.md" --> K2
    AIR -- "rank export (AirDrop)" --> PRO
    PRO -- "submission CSV (team decides)" --> LB[("leaderboard")]
```

## Shared rules (both machines)

1. **Run, check, report.** Pull the machine's branch, run exactly the given command, check the listed log lines,
   then write `run_reports/<date>_<name>_<machine>.md` (command, Val-B table, VERDICT, time, peak memory) and push it
   **before** starting the next run. Give the expected run time before starting.
2. **Never** commit `data/`, `outputs/`, `.venv/` or model files; never modify `reference/`.
3. **Never** regenerate or edit the frozen validation split (`1af2c75a20`).
4. **Never** upload a submission; the team decides, using Val-B — not public-leaderboard bumps.
5. **Pick rules:** a run is a candidate only if its `VERDICT` says `NEW BEST` (> best earlier Val-B + 0.001);
   a blend's per-scenario weights only if they beat its global weights by > 0.001; a single model instead of a blend
   only if it beats the blend by > 0.0015; the chosen file must pass `check-submission` (350,000 rows).
6. One heavy run at a time per machine, plugged in, under `caffeinate -i`. Watch memory with `memory_pressure`
   (alarm below 10 % free), not "Pages free".

## What actually ran (Val-B, frozen split, 4,999 playlists)

| When | Machine | Run | Val-B | Verdict |
|---|---|---|---|---|
| 28 Nov | Pro | level 1 → 2 → 3 | 0.1612 → 0.1671 → 0.1819 | each a new best |
| 28 Nov | Pro | level 5 (30k ranker playlists) | 0.1937 | new best |
| 28 Nov 23:44 | Pro | level 5 + SASRec features | 0.1951 | new best |
| 29 Nov 04:41 | Pro | FINAL (45k playlists, PureSVD, bagging) | 0.1950 | not better |
| 29 Nov 06:59 | Pro | **FINAL B** (+ late features) | **0.1977** | new best |
| 29 Nov 08:22 | Pro | FINAL D (stage-2 reranker) | 0.1974 | not better |
| 29 Nov 08:49 | Pro | FINAL C-light (30k frames + late features) | 0.1971 | not better |
| 29 Nov 09:18 | Pro | blend B + D + C-light | 0.1980 | not better (+0.0003) |
| 29 Nov 09:35 | Air | album injection v1 on FINAL B | 0.1997 | new best |
| 29 Nov 09:50 | Air | **album injection v3** (+ last-seed albums) | **0.2004** | **final submission** |
| 29 Nov 10:30–11:15 | Pro + Air | recall battle, 10 plugins on v3 | ≤ 0.2004 | none better |

Every row links to a report in [`run_reports/`](run_reports/). The reproducible recipe for the final submission is in
the [README](README.md#reproduce-the-final-submission).

## Contents

- [Part A — MacBook Pro M4 Pro (main run machine)](#part-a--macbook-pro-m4-pro-main-run-machine)
- [Part B — MacBook Air (parallel experiments)](#part-b--macbook-air-parallel-experiments)

---

## Part A — MacBook Pro M4 Pro (main run machine)


You are the Claude agent on the **run machine**. Code is written on another laptop and pushed to the
`Kartikeya` branch. Your job: **set up, run the pipeline on the real data, check the outputs, and report back.**
You do not develop features. `HANDOVER.md` explains the project if you need background; the rules below
take priority for you.

### A.1 Rules

1. **Run, check, report.** Work from the `Kartikeya` branch. Do not commit to `Kartikeya` or `main`.
2. **Small fixes are allowed only on the branch `run-fixes`** (see §A.6) when a run fails because of
   something specific to the real data or macOS. Anything bigger: report it, don't fix it.
3. **Never** regenerate or edit the validation split (`data/cache/<profile>/validation*`) once built.
   Ask the user first.
4. **Never** commit `data/`, `outputs/`, `.venv/` or model files. Never modify `reference/`.
5. **Never** upload a submission to the leaderboard yourself; the team decides, based on Val-B.
6. Use the preset `configs/mac_m4pro.yaml` unless the user says otherwise.

### A.2 One-time setup

```bash
git clone https://github.com/Goww-99/kira-deezer-hackathon.git   # or: git fetch && git checkout Kartikeya
cd kira-deezer-hackathon
git checkout Kartikeya
python3 --version                      # must be >= 3.11
python3 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev,notebooks]"
brew install libomp                    # needed later by LightGBM (level 3); harmless now
pytest -q                              # must be all green before any run
```

**macOS: LightGBM + PyTorch in one process (needed for levels 3–5).** With the `rank` and `seq` / `text`
extras, LightGBM can segfault when PyTorch was imported first (two OpenMP runtimes: LightGBM looks for Homebrew's
`libomp`, PyTorch ships its own). Levels 3–5 import both (the title encoder loads PyTorch, the ranker LightGBM).
Fix found on the run machine (redo it after reinstalling torch):

```bash
brew install libomp
TL=.venv/lib/python3.13/site-packages/torch/lib/libomp.dylib   # adjust python3.x to your venv
cp -p $TL $TL.torch-original
ln -sf /opt/homebrew/opt/libomp/lib/libomp.dylib $TL
```

Check: `python -c "import torch, lightgbm; print('ok')"` and `pytest -q` both pass.

**Data.** The raw data must be in `data/raw/` inside the repo (git-ignored):

```bash
python3 download-datasets.py --output data/raw --include-audio   # team code required; links expire after 3 h
```

If the data is already downloaded elsewhere, either symlink it (`ln -s /path/to/dataset data/raw`) or add
`--set data.raw_dir=/path/to/dataset` to every command. The folder must contain `playlists/train/`,
`playlists/test-input/`, `tracks/` and (optional) `embeddings-audio/`. Do not mix an old and a new download
in the same folder (rows would be read twice).

### A.3 Every time new code is pushed

**Local changes:** if you edited files locally (e.g. fixes that were reported back), check whether the new
commit already contains them (commit message / `ORCHESTRATION.md`). If it does, discard yours before pulling:
`git stash` (keep a copy) or `git checkout -- .` (drop them). Otherwise push them to `run-fixes` first (§A.6).


```bash
git checkout Kartikeya && git pull
source .venv/bin/activate
pip install -e ".[dev,notebooks,text,rank,seq]"  # deps may have changed (seq = PyTorch for level 4)
pytest -q                              # if this fails on the Mac but the commit says it passed: report it (§5)
```

Check which milestone is ready: the **Status** table in `README.md` and the latest commit message
(`git log --oneline -5`).

### A.4 What to run per milestone

Time every command (`time python -m ...`) and note peak memory (Activity Monitor, or `/usr/bin/time -l`).

#### M1 — data check (ready now)

```bash
time python -m deezer_apc validate-data --config configs/mac_m4pro.yaml
```

Check:
- It finishes without error. A `SchemaError` means the real files differ from the documented schema:
  report the full message.
- **Test scenarios:** `found` should equal `expected` (702 / 682 / 710 / 722 / 3,500 / 684). `other` = 128 if
  the control file `playlists_test_input-controls-v1.parquet` is in `playlists/test-input/` (rows from any file
  with `control` in its name are treated as controls), otherwise 0. Any `<-- differs` line: report it.
- **Sizes** (from `rules.md`): about 1,000,000 training playlists, ~8.25M catalogue tracks, embedding dim 128.
- **Track occurrences found in metadata** (train and test): should be close to 100%.
- Note the playlist-length distribution and "playlists long enough per scenario".

Output to report: the full printed text, and the file `data/cache/mac_m4pro/data_summary.json`.

#### M2 — validation split (ready)

```bash
time python -m deezer_apc build-split --config configs/mac_m4pro.yaml
```

Builds the validation split **once** and freezes it in `data/cache/mac_m4pro/validation/` (later runs only load
it; running the command again just prints it). Never use `--rebuild` unless the user says the team agreed.

Check the printed table:
- 10,000 playlists in total; `title_10` ≈ 5,000, each other scenario ≈ 1,000; A and B differ by at most 1.
- `seeds` column exactly 0 / 1 / 5 / 10 / 10 / 25.
- `hidden` (mean hidden tracks) > 0 everywhere. No warning like `only N eligible playlists` (that would mean
  the training playlists are too short for a scenario: report it).
- Note the split id (e.g. `validation split 3f9c...`): every experiment row records it.

#### M3 — level 1 baseline (ready)

```bash
time python -m deezer_apc run --level 1 --config configs/mac_m4pro.yaml
```
or open `notebooks/1_baseline.ipynb` and run all cells (same result). Expected on the M4 Pro: roughly
10–25 minutes and a few GB of RAM (most of the time is the candidate loop over 10,000 validation + ~7,100
test playlists; it logs progress every 2,000 playlists). Keep the Mac awake (plugged in, lid open or
`caffeinate -i python -m deezer_apc run ...`): a sleeping laptop makes the run many times slower.

What it prints, and what to check:
1. **Split table** — says `(frozen)` and the same split id as M2.
2. **Candidate recall** (share of hidden tracks found by each generator and by the whole pool, per scenario):
   - `title` is 0 for `first5` / `first10` (no title), `cooc` is 0 for `title_only` (no seeds). That is correct.
   - `POOL` is the ceiling for every later level; it should be clearly above `pop` in every scenario.
3. **Val-B comparison**: `popularity` vs `level 1 blend`, per scenario. Sanity checks:
   - level 1 clearly above popularity overall and in **every** scenario, `title_only` included;
   - `title_25rand` the best scenario; `title_only` the weakest, roughly half of `first5` / `first10`;
   - `title_1` well above `title_only`.
   Anything else (e.g. level 1 below popularity somewhere): report it.
4. **Submission line**: `submission OK ... | 350,000 rows | 7,000 playlists (7,000 evaluated + 0 control)`
   (exact counts depend on the download; evaluated must be 7,000). The file is in `outputs/submissions/`.
5. `outputs/experiments.csv` has a new row (`level 1`, `1_baseline`, split id, scores per scenario).

Validate any submission file again at any time:

```bash
python -m deezer_apc check-submission outputs/submissions/submission_1_<timestamp>.csv --config configs/mac_m4pro.yaml
```

Report: the full printed output, the `experiments.csv` row, time and peak memory. **Do not upload**; the user
decides (the hourly upload slot is shared by the team).

#### Level 1 tuning (ready)

```bash
time caffeinate -i python -m deezer_apc tune --level 1 --config configs/mac_m4pro.yaml
```

Tries each value of `tuning.level1_params` in `configs/mac_m4pro.yaml` **one at a time** (n_cand, cooc_a/b/c) on the
validation split only; no submission is written. Roughly 2–4 minutes per variant (12 variants). It prints a
table of Val-B scores, best first, and logs every variant to `outputs/experiments.csv` (`tune1:...`).
Report the table. Do not edit the presets yourself: the team decides what to keep.

#### Level 2 tuning (ready; run **after** level 2)

```bash
time caffeinate -i python -m deezer_apc tune --level 2 --config configs/mac_m4pro.yaml
```

Tries each value of `tuning.level2_params` in `configs/mac_m4pro.yaml` one at a time: `ease_top` 30k,
`ease_lambda` 200 / 1000, title encoder `title_k` 10 / 60 and `title_min_sim` 0.2 / 0.5, kNN betas, `cooc_a`
0.8, `n_cand` 300 (13 variants + the current settings). To stay affordable it scores a fixed subsample of
4,000 validation playlists (`tuning.max_val_playlists`), reuses the generators a variant does not change, and
reuses the blend weights of the last level-2 run (`weights from the last level-2 run` in the header; if it
says `configured weights`, level 2 has not run on this split). Expected: ~3–5 min per variant, about
50–70 min in total; EASE 30k needs ~4 GB more RAM for about a minute. No submission is written.

Report the table (best first). The scores are on the 4,000-playlist subsample: compare variants with each
other (and with `current settings`), not with the 0.1671 of the full level-2 run.

#### M4 — level 2 modern ensemble (ready)

```bash
time caffeinate -i python -m deezer_apc run --level 2 --config configs/mac_m4pro.yaml
```
or `notebooks/2_ensemble.ipynb`. Expected on the M4 Pro: roughly 30–45 minutes (EASE on 20,000 tracks takes
about a minute and ~5 GB temporarily; candidate loop ~60–100 ms per playlist; weight search a few minutes),
peak RAM roughly 12–16 GB. If memory is tight: `--set candidates.n_cand=100` or
`--set candidates.ease_top=10000`.

Check:
1. Split `(frozen)`, same id as level 1 (`1af2c75a20`).
2. **Candidate recall:** one column per generator (`audio` only if audio is loaded). `POOL` must be **higher
   than level 1's POOL in every scenario** (level 1: 0.117 / 0.220 / 0.212 / 0.207 / 0.240 / 0.300).
   `title_enc` should be the strongest column for `title_only`.
3. **Val-B comparison:** `popularity`, `fixed weights`, `tuned weights`. The chosen blend (best of the two on
   Val-B) must beat level 1 overall (**0.1612**); report per-scenario changes.
4. Log line `title encoder: sentence-transformers ...` (model downloaded once, ~0.5 GB) or `tfidf`
   (fallback if the `text` extra is not installed or no internet). Report which one ran.
5. Submission OK; pools saved in `data/cache/mac_m4pro/level2/` (`cand_val.parquet`, `cand_test.parquet`,
   `weights.json`, `generators.json`) for level 3.

#### M5 — level 3 learned ranker (ready; run **after** level 2)

```bash
pip install -e ".[rank]"     # LightGBM + CatBoost (brew install libomp first, see §2)
time caffeinate -i python -m deezer_apc run --level 3 --config configs/mac_m4pro.yaml
```
or `notebooks/3_ranker.ipynb`. It reads the level-2 pools (`data/cache/mac_m4pro/level2/`); if they are
missing or from another split it stops with a clear message: run level 2 first. Expected on the M4 Pro:
roughly 10–20 minutes (features ~1 min, LightGBM a few minutes, CatBoost depth 6 the longest; skip it with
`--set ranking.use_catboost=false` if it exceeds ~20 min), peak RAM ~5–8 GB.

Check:
1. Val-B comparison rows: `blend` (level 2), `LightGBM`, `CatBoost`, `LightGBM + CatBoost`. The chosen model is
   the best of them, so level 3 can never be below the level-2 blend; report how much it gains per scenario.
2. Feature importance: `blend`, generator ranks/scores, popularity, artist/album overlap and cosines on top is
   normal. Report the top 10. Anything that looks derived from the answer would be a leakage bug.
3. `ranker rows: ... train, ... early-stopping` and the LightGBM best iteration (1 or very small = no signal:
   report it).
4. Submission OK; a `3_ranker` row in `outputs/experiments.csv`.

#### M6 — level 4 SASRec sequence model (ready; run **after** level 2, ideally after level 3)

```bash
pip install -e ".[seq]"      # PyTorch (MPS = Apple GPU is used automatically)
time caffeinate -i python -m deezer_apc run --level 4 --config configs/mac_m4pro.yaml
```
or `notebooks/4_sequence.ipynb`. Trains SASRec on the Apple GPU (preset: 3 epochs, batch 512, capped at
1.5 h), saves it to `data/cache/mac_m4pro/level4/sasrec.pt` (re-runs reload it: no retraining), then retrains
the level-3 rankers with two extra features (`s_sasrec`, `r_sasrec`). Expected: training roughly 20–90 min
(log line per epoch with the loss and elapsed time), then ~15 min like level 3; peak RAM ~8–12 GB.
If MPS errors out: `--set sequence.device=cpu` (much slower) and report the error.

Check:
1. Log `SASRec: vocabulary ... tracks, device mps` and a **decreasing loss** per epoch.
2. **Sanity check table:** `SASRec alone` must clearly beat `popularity` on the seeded scenarios
   (`title_only` is equal by design: no seeds). If it does not, the model is under-trained: report it
   (more epochs: `--set sequence.epochs=6`; the saved model is retrained automatically when settings change).
3. `SASRec features (val): xx% of candidate rows scored` (out-of-vocabulary tracks are NaN).
4. Val-B comparison as in level 3; compare the chosen score with the `3_ranker` row in `outputs/experiments.csv`.
   Submit `submission_4` only if it beats level 3.

#### Level 5 — "level 3+" (ready; independent of levels 2-4)

```bash
time caffeinate -i python -m deezer_apc run --level 5 --config configs/mac_m4pro.yaml
```
or `notebooks/5_plus.ipynb`. The big push for the leaderboard: the ranker trains on **30,000 extra
test-like playlists** (`plus.ranker_playlists`, a second frozen split disjoint from validation, saved in
`data/cache/mac_m4pro/ranker_split/`) instead of ~4,000 Val-A playlists, with new **pair features**
(co-occurrence of each candidate with each seed), the **RP3beta** generator, and the seeds of the scored
playlists added to the training matrix. It builds its own pools: validation 10k, ranker split 30k (in chunks
of 5,000, sampled right away), test 7k. Expected on the M4 Pro: roughly 1.5–2.5 h (candidate building is
~60% of it; logs show progress per chunk), peak RAM ~12–16 GB. If memory gets tight:
`--set plus.chunk_playlists=2500`; if time is short: `--set plus.ranker_playlists=15000`.

Check:
1. `ranker split <id>: 30,000 playlists` (first run) and `ranker rows: ... train, ... early-stopping`.
2. Candidate recall has an `rp3` column; POOL at least level 2's (0.181 / 0.348 / 0.370 / 0.379 / 0.407 / 0.533).
3. Val-B comparison `blend` vs `LightGBM`: report both per scenario and compare with level 2 (0.1671) and
   level 3 in `outputs/experiments.csv`.
4. Feature importance: are `co_*`, `lift_*`, `same_album_last` in the top 25?
5. Submission OK (350,000 rows). Do not upload: the team decides by Val-B.

**Saved features:** level 5 saves its feature frames in `data/cache/mac_m4pro/level5/` (a few GB). A later
`run --level 5` that only changes `ranking.*` settings reuses them and just retrains the ranker (minutes);
changing generators / candidate / plus settings rebuilds them automatically.

#### Tune 4 — SASRec settings (ready; after level 2)

```bash
time caffeinate -i python -m deezer_apc tune --level 4 --config configs/mac_m4pro.yaml
```

The level-4 report showed SASRec under-trained (loss 6.82 -> 5.35 -> 4.37 over 3 epochs, still falling). Tries
each value of `tuning.level4_params` one at a time: `epochs` 6 / 10, `target` next, `dim` 256. Per variant
SASRec is trained on MPS (~3.5 min per epoch at dim 128; dim 256 is slower), its features are added to the
level-3 features (computed once) and the rankers are retrained; scored on the **full** Val-B (comparable with
level 4 = 0.1821). Every trained SASRec is kept (`level4/sasrec_<hash>.pt`); the current settings reuse your
existing 3-epoch model. Expected: ~1.5–2 h in total (epochs 10 alone ~35 min).

Report the table and the "model behind each row; SASRec alone" list. If a variant wins clearly (> +0.002),
set it in the preset and `run --level 4` (reuses that model: ~5 min) for its submission.

#### Tune 3 and tune 5 — ranker settings (ready)

```bash
time caffeinate -i python -m deezer_apc tune --level 3 --config configs/mac_m4pro.yaml   # after level 2 (+3)
time caffeinate -i python -m deezer_apc tune --level 5 --config configs/mac_m4pro.yaml   # after run --level 5
```

Retrains only the rankers for each value in `tuning.level3_params` / `tuning.level5_params` (one change at a
time): `max_neg` 200 / 300 (level 3 only), `lgbm_num_leaves` 127 / 255, `lgbm_learning_rate` 0.03,
`lgbm_min_child_samples` 20 / 100, `lgbm_objective` rank_xendcg, `lgbm_bag` 3 (3 LightGBM seeds averaged) and
`per_scenario` true (best model per scenario, chosen on held-out Val-A, e.g. the blend for title_only).
Features are computed (level 3) or loaded (level 5) once; CatBoost is reused when a variant does not touch it.
Scores are on the **full** Val-B, so they are directly comparable with the level runs. Expected: tune 3
~1–3 min per variant (~20–30 min), tune 5 ~5–10 min per variant (LightGBM on millions of rows).

Level 5 now trains CatBoost too on the Mac (`plus.use_catboost: true`; in levels 3-4 CatBoost and the
average beat LightGBM alone), ~10 min more; the level-5 grid adds CatBoost depth 8 / 2,000 iterations.

Report the table and the "model behind each row" list. To keep the winner(s): set them in the preset (or pass
`--set ranking....`) and re-run the level (`run --level 3` ~3 min; `run --level 5` reuses the saved features).
No submission is written by `tune`.

#### Level 5 + SASRec features — DONE 23:44: Val-B **0.1951** (+0.0014), new reference

Result: NDCG 0.2222, Recall 0.1739; every seeded scenario up, title_only down (CatBoost picked instead of the
blend; now pinned with `ranking.fixed_choice: {title_only: blend}`). `submission_5_20261128-234419.csv` is
the new reference file (agreed margin is now 0.001, see the VERDICT rule below).

The preset now has `sequence.epochs: 10` and `plus.sasrec_features: true`, so no `--set` is needed:

```bash
git pull
caffeinate -i python -m deezer_apc run --level 5 --config configs/mac_m4pro.yaml
```

- **No rebuild.** It reuses the saved level-5 frames and adds two SASRec scores (`s_sasrec`, `c_sasrec`) to
  every row.
- **No leakage.** This SASRec is trained without the validation **and** without the 30k ranker playlists,
  saved as `level5/sasrec_plus_<hash>.pt`.
- **Time:** SASRec training, 10 epochs at ~3.4 min = ~35 min (log `SASRec epoch k/10`), + ~15 min of ranker
  training. About 50–60 min in total; peak RAM ~10 GB.
- **Check:** log line `SASRec level-5 features: xx.x% of ... rows scored` (expect well above 50%), and LightGBM
  best iteration well above 1 (lambdarank).
- **Report:** the Val-B table against level 5's 0.1937 (0.1938 with lambdarank), and where `s_sasrec` /
  `c_sasrec` appear in the feature importance.
- **Keep it** (upload `submission_5`) only if it beats 0.1937 by more than about +0.002. Otherwise
  `submission_level5.csv` stays the best file; no rerun needed.

#### Recall focus — tune 5 (recall grid) + audio study (after level 5 + SASRec)

Leaderboard (level 5): NDCG 0.234, Recall 0.166. Current best on Val-B: 0.1951 (level 5 + SASRec; the saved
SASRec model is reused, no retraining). The score is their harmonic mean, so at these values a Recall
point is worth about 2× an NDCG point. Two runs, one after the other:

```bash
caffeinate -i python -m deezer_apc tune --level 5 --config configs/mac_m4pro.yaml   # ~50–60 min
caffeinate -i python -m deezer_apc audio-study --config configs/mac_m4pro.yaml      # ~10–20 min, reads audio only
```

**Tune 5 (recall grid):** 6 variants on the saved frames (no rebuild): current settings, LightGBM
`lgbm_truncation_level` 100 / 200, CatBoost loss `QuerySoftMax` / `PairLogit`, CatBoost early stopping on
`RecallAt:top=50`. Report:
1. The Val-B table, plus the "model behind each row" lines, which now show `[NDCG …, Recall …]`.
2. **`Recall@k on Val-B`**: R@50 / R@100 / R@200 / pool per variant. Hits at ranks 51–200 are near misses a better
   ranking could pull up; `pool` is the ceiling of the current candidates.
3. **`Recall@k per scenario`** table of the best variant.

**Audio study:** compares the audio vectors the pipeline uses (1024 → 128 uncentred projection, re-quantised to
int8) with the full vectors as shipped, at 128 / 256 / 512 dims. Report the whole printed table (`overlap@50`,
`same artist@10`, `int8 levels`, `variance kept`) and the median cosine line. Nothing in the pipeline changes.

#### FINAL RUN on the M4 Pro (overnight, after the recall tune 5 and the audio study)

One rebuild that combines everything that worked, in its own folder (`plus.tag=_final`), so the current level-5
frames and submissions stay untouched. It ends with a **VERDICT** line: `NEW BEST … -> submit <file>` only if it
beats the best earlier level-5/6 Val-B in `outputs/experiments.csv` by more than 0.001, otherwise
`NOT better -> keep …`. Never upload a run whose verdict is NOT better.

**Fill in the command from the earlier reports (rules):**

| Part | Rule | If the rule fails |
|---|---|---|
| `ranking.zoo` | always `{lgbm_objective: binary}` (pointwise LightGBM: cheap, recall-friendly), plus the **2 best tune-5 variants by Recall** (from the `[NDCG …, Recall …]` lines) whose overall score is ≥ current settings − 0.0005, written as overrides, e.g. `{catboost_loss: QuerySoftMax}` | fewer entries (0–1) |
| `data.audio_center=true` | audio study: `centred PCA -> int8 (fix)` beats `pipeline now` by ≥ 0.03 overlap@50 at dim 128 | leave out |
| `data.audio_dim=256` | with the fix on: `centred … 256` beats `centred … 128` by ≥ 0.03 overlap@50 | keep 128 |
| `candidates.n_cand=250` | tune 5 `Recall@k` of the best variant: R@200 ≥ 0.8 × pool (ranking already finds most of the pool, so the pool limits) | keep 200 |
| `plus.sasrec_features` | on in the preset (level 5 + SASRec: +0.0014, `s_sasrec` = #3 feature) | |

```bash
git pull
caffeinate -i python -m deezer_apc run --level 5 --config configs/mac_m4pro.yaml \
  --set plus.tag=_final \
  --set "plus.generators=[pop, title, title_enc, cooc, item_knn, user_knn, ease, emb, audio, artist, rp3, svd]" \
  --set plus.ranker_playlists=45000 --set plus.hard_neg=50 \
  --set ranking.lgbm_bag=3 --set ranking.catboost_bag=2 \
  --set "ranking.zoo=[{lgbm_objective: binary}, {<best recall variant>}, {<second>}]" \
  [--set data.audio_center=true] [--set data.audio_dim=256] [--set candidates.n_cand=250]
```

- **Time:** about 3.5–4.5 h. With `audio_center`, the dataset is re-read once (~15–25 min). New 45k ranker
  split and all candidates (~2 h, PureSVD included), SASRec retrained for the new split (~35 min), rankers
  (~1–1.5 h: LightGBM × 3, CatBoost × 2, zoo). Peak RAM expected 10–14 GB.
- **Check:** `ranker split …: 45,000 playlists`; an `svd` column in the candidate recall table; the Val-B table now
  also has `zoo0`, `zoo1`, `all models`; the `model zoo:` lines; the **VERDICT** line.
- **Report** as `run_reports/2026-11-29_final_mac_m4pro.md`: the full command used, the Val-B table, NDCG / Recall
  of the chosen model, per-scenario choice, the verdict line, time and peak RSS.
- If memory gets tight (swap growing): stop, add `--set plus.chunk_playlists=2500`, restart (splits are saved).
- `plus.hard_neg=50` also saves 50 *hard* negatives per ranker playlist (highest blend score among the negatives
  not drawn), flagged. FINAL does **not** train on them (default); FINAL B below does.

#### FINAL B on the M4 Pro — re-run on the FINAL's frames (right after FINAL, ~1.5–2 h, no rebuild)

The FINAL started at 01:35 on code `e2671f8`: its frames have **no hard negatives** (so `use_hard_neg` is not
possible) and it writes **no rank export** (needed for the morning blend). FINAL B fixes the export and adds
the cheap extras on the **same frames**:

```bash
git pull
caffeinate -i python -m deezer_apc run --level 5 --config configs/mac_m4pro.yaml \
  --set plus.tag=_final \
  --set "plus.generators=[pop, title, title_enc, cooc, item_knn, user_knn, ease, emb, audio, artist, rp3, svd]" \
  --set plus.ranker_playlists=45000 \
  --set ranking.lgbm_bag=3 --set ranking.catboost_bag=2 --set ranking.catboost_iterations=2000 \
  --set "ranking.zoo=[{lgbm_truncation_level: 200}, {catboost_loss: QuerySoftMax}, {lgbm_objective: binary}]" \
  --set data.audio_center=true \
  --set plus.late_features=true
```

- Exactly the FINAL's `--set` list (do **not** add `plus.hard_neg`: that would rebuild for ~4 h), plus the
  `binary` zoo entry and `plus.late_features=true`: new columns added to the saved frames (`art_aff` related-artist
  affinity, `artist_pop_rank`, `album_pop_rank`, next-track transitions `trans1_last` / `trans5_last` /
  `trans5_last3` / `fwd_share`), and the `*_last` features blanked for `title_25rand` (random seeds). They are
  computed from a context without the validation and ranker playlists (val / train rows) or from the full
  training set (test rows): log line `late features on the saved frames …` with its time (expect ~10–30 min).
- If the late-features step takes more than ~45 min or fails: stop, rerun without `plus.late_features=true`.
- **Check:** the log says "reusing saved feature frames" (if it says "do not match", stop and report); SASRec is
  loaded, not retrained; the `rank export (for blend): …` line; the VERDICT (compares with FINAL too).
- Report as `run_reports/2026-11-29_final_b_mac_m4pro.md` (command, Val-B table, NDCG / Recall, VERDICT, export
  path, time, peak RSS).

#### Schedule and pick rules for the rest of the night (decided in advance)

> **07:30 CHANGE (to save time): stop FINAL C now (Ctrl-C), `git pull`, then run in this order:**
> 1. **FINAL D** (stage 2, section 2b below) **right away**: ~75–85 min, ends ~09:00.
> 2. **FINAL C-light** right after FINAL D (~60–70 min, ends ~10:10): FINAL C's command below but with
>    `--set ranking.catboost_bag=1` and **without** the `ranking.zoo` line (the zoo and the second CatBoost added
>    nothing in FINAL B: zoo models and the per-scenario choice were within 0.0002, and they cost ~55 min):
>    ```bash
>    caffeinate -i python -m deezer_apc run --level 5 --config configs/mac_m4pro.yaml >      --set data.audio_center=true >      --set ranking.lgbm_bag=3 --set ranking.catboost_bag=1 --set ranking.catboost_iterations=2000 >      --set plus.late_features=true
>    ```
>    Same checks and report as FINAL C (`run_reports/2026-11-29_final_c_mac_m4pro.md`).
> 3. **Blend (~10:15):** FINAL B + FINAL D + FINAL C-light exports (+ the Air's, if any), step 3 below.
> If FINAL D fails: report the error, then run FINAL C-light anyway (the blend of B + C-light is the fallback).


The MacBook Air is paused until ~07:30, so **this Mac produces two different models itself** for the blend:

1. **FINAL B** (right after FINAL, ~1.5–2 h): see above. Writes `outputs/exports/ranks_mac_m4pro_final_<time>.parquet`.
2. **FINAL C** (right after FINAL B, ~1–1.5 h, no rebuild): the **original level-5 frames** (`level5/`: 30k ranker
   playlists, no svd, built before the audio fix: a different model from `_final`) with the same extras:

   ```bash
   caffeinate -i python -m deezer_apc run --level 5 --config configs/mac_m4pro.yaml \
     --set data.audio_center=true \
     --set ranking.lgbm_bag=3 --set ranking.catboost_bag=2 --set ranking.catboost_iterations=2000 \
     --set "ranking.zoo=[{lgbm_truncation_level: 200}, {catboost_loss: QuerySoftMax}, {lgbm_objective: binary}]" \
     --set plus.late_features=true
   ```
   - `data.audio_center=true` only avoids re-reading the data (FINAL rewrote the dataset cache with it); the saved
     `level5/` frames are reused as they are. Check: "reusing saved feature frames" (if "do not match": stop),
     SASRec loaded (`sasrec_plus_19e45701.pt`), the VERDICT, `rank export (for blend): …ranks_mac_m4pro_<time>`.
   - Report `run_reports/2026-11-29_final_c_mac_m4pro.md` (command, Val-B table, NDCG / Recall, VERDICT, export,
     time, peak RSS).
2b. **FINAL D — stage 2** (runs FIRST now, see the 07:30 change above; ~75–85 min,
   no rebuild): FINAL B's `_final` frames + late features, a lighter stage 1 (no zoo, one CatBoost) and the new
   **stage-2 reranker** (`ranking.s2_enable`): a second LightGBM re-orders each playlist's top 150, trained on the
   full Val-A pools (real hard negatives around rank 50, which stage 1 never sees), cross-fitted on the two Val-A
   halves and early-stopped on the exact challenge metric. It adds the label `stage 2` (column `p_s2`).

   ```bash
   caffeinate -i python -m deezer_apc run --level 5 --config configs/mac_m4pro.yaml      --set plus.tag=_final      --set "plus.generators=[pop, title, title_enc, cooc, item_knn, user_knn, ease, emb, audio, artist, rp3, svd]"      --set plus.ranker_playlists=45000      --set ranking.lgbm_bag=3 --set ranking.catboost_bag=1 --set ranking.catboost_iterations=2000      --set data.audio_center=true --set plus.late_features=true      --set ranking.s2_enable=true --set ranking.per_scenario=false
   ```
   - **Check:** "reusing saved feature frames" (if "do not match": stop); SASRec loaded; the two stage-2 lines
     `LightGBM: … training rows, best iteration N` (N should be > 50 and < 3000); the line
     `stage 2: K=150, base=p_avg, alpha=…, best iterations=[…], out-of-fold Val-A score base=… stage 2=…
     (delta …)`; the Val-B row `stage 2`; the VERDICT; the `rank export` line.
   - If it fails or runs out of memory: report the error and skip it (FINAL B stays the incumbent).
   - Report `run_reports/2026-11-29_final_d_mac_m4pro.md`: command, Val-B table (with NDCG / Recall of `stage 2`
     and of `LightGBM + CatBoost`), the full `stage 2:` line, VERDICT, export, time, peak RSS.
   - **Pick rule for stage 2:** use FINAL D's file only if its VERDICT is NEW BEST (Val-B > 0.1987, i.e. FINAL B
     + 0.001) **and** the out-of-fold Val-A delta is > 0. Otherwise its export still goes into the blend.
3. **Blend (~09:30–10:00):** FINAL B + FINAL C (+ FINAL D), plus the Air's latest export if one has arrived by then:
   `blend --config configs/mac_m4pro.yaml --inputs <final B export> <final C export> [<final D export>] [<air export>]`.
   Report `run_reports/2026-11-29_blend_mac_m4pro.md`.
4. **If FINAL B's Val-B is more than 0.0015 below FINAL's:** replace FINAL C by FINAL B's command with
   `--set plus.late_features=false` (the late features hurt; this gives the FINAL model's export instead).
5. **Pick rules (Val-B; the private leaderboard decides, so never pick by public-leaderboard bumps):**
   - use `blend` (per-scenario weights) only if it beats `blend (global weights)` by more than 0.001; otherwise
     use the global blend;
   - use a single model instead of the blend only if it beats the blend by more than 0.0015;
   - the file must have a NEW BEST VERDICT and pass `check-submission` (350,000 rows).

#### MORNING — blend with the MacBook Air's final model (~10 min, after FINAL B and the Air's FINAL)

Every level-5 run now also writes `outputs/exports/ranks_<preset><tag>_<time>.parquet` (its best 300 tracks per
playlist; the path is printed as `rank export (for blend): …`). The Air sends its best export file (AirDrop) to
this Mac, into `outputs/exports/`. Then:

```bash
caffeinate -i python -m deezer_apc blend --config configs/mac_m4pro.yaml \
  --inputs outputs/exports/ranks_mac_m4pro_final_<time of the better of FINAL / FINAL B>.parquet \
           outputs/exports/ranks_mac_air_r25k_<time>.parquet
```

- **What it does:** merges the two rankings per (playlist, track) and tries the weights 0 / 0.25 / 0.5 / 0.75 / 1
  per file on the Val-A playlists neither model trained on (100 % one file is allowed, so the blend can only fall
  back to the better model), measures on Val-B and writes `submission_7`. A scenario gets its own weights only if
  they beat the global ones on that scenario's Val-A playlists by more than 0.002 (line `per-scenario weights`).
- **Check:** each input's `Val-B … on its machine, … recomputed here` (must agree within 0.002, otherwise stop and
  report); the weights and per-scenario weights; the Val-B table (each input, `blend (global weights)`, `blend`);
  the **VERDICT** line (compared with both inputs and
  everything earlier on this Mac).
- **Report** as `run_reports/2026-11-29_blend_mac_m4pro.md`: the command, the weights, the Val-B table, NDCG / Recall
  of the blend, the verdict, the submission line.
- Pick the Pro input from the run whose VERDICT was NEW BEST (FINAL or FINAL B). If neither was, there is no export of
  the 0.1951 run (it ran before exports existed): run `run --level 5 --config configs/mac_m4pro.yaml` once more
  (~50 min, frames and SASRec reused) to get one, or blend only if time allows.

#### Level 6 — not needed on the M4 Pro any more

On the MacBook Air the level 3 + level 5 ensemble gave level 3 a weight of 0 (0.1824 vs 0.1924), so it adds
nothing. Branch `Kartikeya_2` is now the Air's own build. The old instructions below are kept for reference only.

```bash
git fetch && git checkout Kartikeya_2 && git pull
pip install -e ".[dev,text,rank]"
caffeinate -i python -m deezer_apc run --level 6 --config configs/mac_m4pro.yaml
```

- **Inputs:** the level-2 pools and the level-5 features already on this Mac. Nothing is rebuilt: the level-3
  and level-5 rankers are retrained from them (~3 min + ~10 min with CatBoost).
- **What it does:** rank-averages the two rankers. A track one model did not propose counts as ranked last.
  The weights are chosen on Val-A playlists that neither model trained on, then the result is reported on
  Val-B. Writes `submission_6`.
- **Expected:** ~20–40 min, peak RAM ~10 GB.
- **Objective:** the preset now uses `lambdarank` (tune 5: `rank_xendcg` left LightGBM at best iteration 1 in level 5),
  so no extra `--set` is needed.

Check / report:
1. `ensemble weights (chosen on N untouched Val-A playlists)`: the weights and N.
2. The Val-B table: `level3`, `level5` (should be ~0.1819 / ~0.1937) and `ensemble`. Submit `submission_6`
   only if `ensemble` beats `level5`.
3. Submission OK (350,000 rows).

Afterwards switch back: `git checkout Kartikeya` (tune 4 and the rest of this file live there).

Later levels: none planned (M7 = documentation).

### A.5 How to report back

Write the report in a message the user can paste to the other agent:

```
Commit: <git rev-parse --short HEAD>   Machine: M4 Pro 24 GB   Preset: mac_m4pro
Command: <exact command>
Result: OK | FAILED
Time: <wall clock>   Peak memory: <GB>
Output: <full printed text, or the traceback>
Val-B table: <per-scenario scores, from M2 on>
Notes: <anything surprising>
```

For a failure, include the **full traceback** and the output of `pip list | grep -Ei "duckdb|pyarrow|pandas|numpy"`.

### A.6 Fixing something yourself (`run-fixes` branch)

Only for small, clearly local problems (e.g. a column type in the real data that the loader rejects, a
macOS path issue). Never change validation logic, the metric, model logic or configs' meaning.

```bash
git checkout Kartikeya && git pull
git checkout -B run-fixes
# make the minimal fix + add or adjust a test that reproduces the problem
pytest -q && ruff check . && ruff format --check .
git commit -m "fix: <what> (found on real data, M<k>)"
git push -u origin run-fixes
```

Then tell the user: what failed, what you changed, and the commit hash. The other agent merges `run-fixes`
into `Kartikeya`; after that, go back to `Kartikeya` (`git checkout Kartikeya && git pull`) and delete your local
`run-fixes` branch (`git branch -D run-fixes`).

### A.7 Things that are normal (don't report as bugs)

- First `validate-data` run reads the raw files (a few minutes for 1M playlists / 8.25M tracks); later runs
  load the cache in seconds. The dataset cache takes a few GB under `data/cache/`.
- Changing any `data.*` setting or re-downloading data rebuilds the dataset cache automatically.
- "unexpected extra columns ... (ignored)" warnings.
- Commands for milestones not pushed yet print `not implemented yet (planned for M<k>)` and exit with code 3.

---

## Part B — MacBook Air (parallel experiments)

Goal: an independent run of the new approach on the MacBook Air, from scratch.

- **Level 5, "Plan B":** a ranker trained on extra test-like playlists, with pair features. Candidates come
  from 12 generators, including the new **PureSVD**.
- **Level 6:** a rank-average **ensemble** of the level 3 ranker and the level 5 ranker.

Output: `outputs/submissions/submission_6_<timestamp>.csv` (350,000 rows). Decide on uploads with the team,
using Val-B.

### B.1 Setup (once)

```bash
git clone https://github.com/Goww-99/kira-deezer-hackathon.git
cd kira-deezer-hackathon
git checkout Kartikeya_2
python3 --version                                  # >= 3.11
python3 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev,text,rank]"
brew install libomp
pytest -q                                          # all must pass
```

**LightGBM + PyTorch in one process** (the title encoder loads PyTorch, the ranker loads LightGBM). Without
this fix the run can crash with a segfault:

```bash
TL=$(python -c "import torch, os; print(os.path.join(os.path.dirname(torch.__file__), 'lib', 'libomp.dylib'))")
cp -p "$TL" "$TL.torch-original"
ln -sf /opt/homebrew/opt/libomp/lib/libomp.dylib "$TL"
python -c "import torch, lightgbm; print('ok')"
```

**Data** (about 4.5 GB, needs the team code). Put it in `data/raw/`:

```bash
python3 download-datasets.py --output data/raw --include-audio
```

If the data is already somewhere else on this Mac: `ln -s /path/to/dataset data/raw`.

### B.2 Runs (one at a time, Mac plugged in)

Use `caffeinate -i` so the Mac does not sleep. All commands use `--config configs/mac_air.yaml`.

| # | Command | Time on the Air (estimate) | Output |
|---|---|---|---|
| 1 | `caffeinate -i python -m deezer_apc validate-data --config configs/mac_air.yaml` | 3–5 min | data check |
| 2 | `caffeinate -i python -m deezer_apc run --level 2 --config configs/mac_air.yaml` | 30–45 min | pools for level 3, `submission_2` |
| 3 | `caffeinate -i python -m deezer_apc run --level 5 --config configs/mac_air.yaml` | 2.5–4 h | `submission_5` + saved features |
| 4 | `caffeinate -i python -m deezer_apc run --level 6 --config configs/mac_air.yaml` | 20–40 min | `submission_6` (ensemble) |

If short on time, run 3 alone gives a complete `submission_5`. Run 4 needs runs 2 and 3.

**Optional, only if the M4 Pro's tune 4 shows SASRec helps** (the team will say):

```bash
caffeinate -i python -m deezer_apc run --level 5 --config configs/mac_air.yaml --set plus.sasrec_features=true
```

This adds SASRec scores to the saved level-5 frames, with no rebuild: about 10–35 min of SASRec training plus
~15 min of ranking.

#### Round 2 — bigger ranker training set (after runs 1–4)

Round 1 on this Air: level 5 = **0.1924**, level 6 = the same (level 3 got weight 0). LightGBM was stuck at
iteration 1 (old code). Round 2 trains a second level-5 ranker on **25,000** playlists (instead of 15,000),
from a different random draw, and the ensemble combines the two Air rankers. The 15k frames are kept.

```bash
git pull                     # lambdarank fix + round-2 preset
caffeinate -i python -m deezer_apc run --level 5 --config configs/mac_air.yaml \
  --set plus.tag=_r25k --set plus.ranker_playlists=25000 --set plus.ranker_seed=8
caffeinate -i python -m deezer_apc run --level 6 --config configs/mac_air.yaml
```

| # | Run | Time on the Air (estimate) | Output |
|---|---|---|---|
| 5 | level 5, tag `_r25k` | 1.5–2 h (new ranker split + all candidates rebuilt in `level5_r25k/`) | `submission_5` + saved features |
| 6 | level 6 (preset: `level5` + `level5_r25k`, no level 3) | 35–50 min (both rankers retrained) | `submission_6` |

Memory: run 5 is expected to peak around 10–11 GB (round 1 with 15k: 8.8 GB). If it gets tight, stop and add
`--set plus.chunk_playlists=1500`; nothing else changes.

#### Round 3 — recall focus + audio study (after round 2)

Round 2 result (2026-11-29): 25k level 5 = **0.1940** (NDCG 0.2215, Recall 0.1726, LightGBM healthy at
iteration 456); level 6 (15k + 25k) = 0.1942, only +0.0001, so the 15k ranker adds nothing: build on the 25k.
This Air's best so far = 0.1942; the FINAL's VERDICT must beat it by more than 0.001.

Leaderboard (level 5): NDCG 0.234, Recall 0.166. A Recall point is worth about 2x an NDCG point in the score.
Tune 5 runs on the 25k frames from round 2 (no rebuild); the audio study only reads audio.

```bash
git pull
caffeinate -i python -m deezer_apc tune --level 5 --config configs/mac_air.yaml   --set plus.tag=_r25k --set plus.ranker_playlists=25000 --set plus.ranker_seed=8
caffeinate -i python -m deezer_apc audio-study --config configs/mac_air.yaml
```

| # | Run | Time on the Air (estimate) |
|---|---|---|
| 7 | tune 5: 6 variants (truncation 100 / 200, CatBoost QuerySoftMax / PairLogit, early stop on Recall@50) | 60–80 min |
| 8 | audio study (128 / 256 / 512 dims vs the full vectors) | 10–20 min, ~3 GB |

Report: the tune table with the `[NDCG …, Recall …]` lines, the `Recall@k on Val-B` lines, the per-scenario
Recall@k table, and the whole audio-study table.

#### FINAL RUN on the Air (after round 3) — no rebuild

It retrains the 25k level-5 ranker with everything cheap that worked: SASRec features, seed bagging and a model
zoo of the best recall variants. The frames from round 2 are reused. The run ends with a **VERDICT** line:
`NEW BEST … -> submit <file>` only if it beats this Air's best earlier level-5/6 Val-B by more than 0.001,
otherwise `NOT better -> keep …`. Never upload a run whose verdict is NOT better.

**Fill in from the earlier reports (rules):**

| Part | Rule | If the rule fails |
|---|---|---|
| `ranking.zoo` | the **2 best round-3 tune-5 variants by Recall** whose overall score is ≥ current settings − 0.0005, as overrides, e.g. `{catboost_loss: QuerySoftMax}` | fewer entries (0–1) |
| `plus.sasrec_features=true` + `sequence.epochs=10` | **yes**: on the M4 Pro it gave +0.0014 (0.1937 -> 0.1951), every seeded scenario up | |

```bash
git pull
caffeinate -i python -m deezer_apc run --level 5 --config configs/mac_air.yaml \
  --set plus.tag=_r25k --set plus.ranker_playlists=25000 --set plus.ranker_seed=8 \
  --set ranking.lgbm_bag=3 --set ranking.catboost_bag=2 \
  --set "ranking.zoo=[{<best recall variant>}, {<second>}]" \
  --set plus.sasrec_features=true --set sequence.epochs=10
```

- **Time:** about 1.5–2.5 h. SASRec (10 epochs on the Air's GPU) ~45–75 min, capped at 3 h by the preset;
  rankers ~1 h (LightGBM × 3, CatBoost × 2, zoo).
- **Check:** `level 5: reusing saved feature frames`; the Val-B table now also has `zoo0`, `zoo1`, `all models`;
  the `model zoo:` lines; the **VERDICT** line.
- **Report** as `run_reports/2026-11-29_final_mac_air.md`: the full command used, the Val-B table, NDCG / Recall of
  the chosen model, the verdict line, time and peak memory.

#### REBUILD (after the FINAL): SASRec + related-artist candidate sources + hard negatives (~3–3.5 h)

A new level-5 build in its own folder (`plus.tag=_seq`; the `_r25k` frames, submission and export stay).
New: the generator `seq` adds SASRec's top tracks to every candidate pool (more of the hidden tracks get a
chance; the same SASRec model also feeds the `s_sasrec` / `c_sasrec` features), and 50 hard negatives per
ranker playlist are saved (flagged). Copy the FINAL's SASRec model first so it is reused, not retrained (~1 h
saved; same split and settings, so the file matches):

```bash
git pull
mkdir -p data/cache/mac_air/level5_seq && cp data/cache/mac_air/level5_r25k/sasrec_plus_*.pt data/cache/mac_air/level5_seq/
caffeinate -i python -m deezer_apc run --level 5 --config configs/mac_air.yaml \
  --set plus.tag=_seq --set plus.ranker_playlists=25000 --set plus.ranker_seed=8 \
  --set "plus.generators=[pop, title, title_enc, cooc, item_knn, user_knn, ease, emb, audio, artist, rp3, svd, seq, artist_cooc]" \
  --set plus.hard_neg=50 --set plus.sasrec_features=true --set sequence.epochs=10 \
  --set ranking.lgbm_bag=3 --set ranking.catboost_bag=2 \
  --set "ranking.zoo=[<same list as the FINAL>]"
```

- Also new: `artist_cooc` proposes the top tracks of the **related artists** (artists that share playlists with
  the seeds' artists; the `artist` generator only has the seeds' own artists) and adds the features `art_aff`
  (related-artist score) and `artist_pop_rank`.
- **Check:** `seq` and `artist_cooc` columns in the candidate recall table and POOL higher than round 2's in most
  scenarios; `art_aff` in the feature importance;
  `SASRec epoch` lines only if the model was not reused; the VERDICT line; the `rank export (for blend)` path.
- **Then, if it finishes before ~09:00:** the same command plus `--set ranking.use_hard_neg=true` (~1 h, no
  rebuild: trains on the hard negatives too; VERDICT decides).
- **Report** as `run_reports/2026-11-29_rebuild_seq_mac_air.md` (and `..._hardneg_...` for the second run):
  command, candidate recall table, Val-B table, NDCG / Recall, VERDICT, export path, time, peak memory.
- If memory gets tight: stop, add `--set plus.chunk_playlists=1500`, restart.

#### AIR FINAL-S2 — 29 Nov morning: run THIS now, instead of the FINAL / REBUILD above (~60–80 min, no rebuild)

On the Pro, the "late features" gave +0.0027 (Val-B 0.1950 -> 0.1977, leaderboard 0.195 -> 0.197), and a new
**stage-2 reranker** is being tested there. This step gives the Air the same two upgrades on its **own** saved
`_r25k` frames (its own ranker split: a different model, which is what the morning blend needs):

- `plus.late_features=true`: extra columns added to the saved frames at run time (related-artist affinity
  `art_aff`, artist / album popularity ranks, next-track transitions); computed from playlists that exclude the
  scored ones. No rebuild.
- `ranking.s2_enable=true`: a second LightGBM re-orders each playlist's top 150, trained on the full Val-A pools
  (the hard calls around rank 50 that the first ranker never sees), cross-fitted on the two Val-A halves and
  early-stopped on the exact challenge metric. New Val-B row `stage 2`.

```bash
git pull
caffeinate -i python -m deezer_apc run --level 5 --config configs/mac_air.yaml   --set plus.tag=_r25k --set plus.ranker_playlists=25000 --set plus.ranker_seed=8   --set ranking.lgbm_bag=3 --set ranking.catboost_bag=1   --set plus.late_features=true   --set ranking.s2_enable=true --set ranking.per_scenario=false
```

- **Only if** the folder `<cache_dir>/mac_air/level5_r25k/` already contains a `sasrec_plus_*.pt` file (from an
  earlier FINAL), also add `--set plus.sasrec_features=true --set sequence.epochs=10`. If there is no such file,
  do **not** add it (training SASRec would take too long now).
- **Check:** "reusing saved feature frames" (if it says "do not match": stop and report); the line
  `late features on the saved frames … done in …`; the two stage-2 `LightGBM: … best iteration N` lines (N > 50,
  < 3000); the line `stage 2: K=150, base=…, alpha=…, out-of-fold Val-A score base=… stage 2=… (delta …)`; the
  Val-B table (rows `stage 2`, `LightGBM + CatBoost`); the VERDICT; the `rank export (for blend): …` path.
- **If memory gets tight** (swap grows fast or the run is killed): rerun the same command without
  `--set plus.late_features=true`.
- **As soon as it ends:** AirDrop the export file `outputs/exports/ranks_mac_air_r25k_<time>.parquet` to the
  MacBook Pro (into its `outputs/exports/`), **by 10:00 at the latest**; then write
  `run_reports/2026-11-29_air_final_s2.md` (command, Val-B table with NDCG / Recall, the full `stage 2:` line,
  VERDICT, export path, time, peak RSS) and commit + push it to `Kartikeya_2`. Do not upload any CSV.

#### MORNING — send the final ranking to the MacBook Pro (1 min)

Every level-5 run now also writes `outputs/exports/ranks_mac_air<tag>_<time>.parquet` (path printed as
`rank export (for blend): …`). Take the file of this Air's best run (the FINAL if its VERDICT said NEW BEST,
otherwise round 2's 25k run) and AirDrop it to the MacBook Pro. The Pro blends it with its own final model
(`blend`, ~10 min); this Air's own `submission_5` stays the fallback. Write the file name you sent in the final
report.

### B.3 What to check

- **Run 1:** the test scenarios found must be exactly 702 / 682 / 710 / 722 / 3,500 / 684.
- **Run 2:** the last table, `tuned weights`, should be about **0.167**. That is the M4 Pro reference, on the
  same validation playlists.
- **Run 3:**
  - The candidate recall table must have an `svd` column.
  - The `Val-B comparison` table compares the blend with the rankers.
  - Write down the chosen model's score: the M4 Pro reference is level 3 = **0.1826**.
- **Run 4:** the table lists `level3`, `level5`, `ensemble` and the weights. Keep the **ensemble** if it
  beats both sources.

- **Run 5:** `ranker split ...: 25,000 playlists`; LightGBM best iteration well above 1 (lambdarank). Compare
  the chosen model with round 1's **0.1924**.
- **Run 6:** the table lists `level5` (15k ranker, now with lambdarank), `level5_r25k` and `ensemble`, plus the
  weights. Submit `submission_6` only if `ensemble` beats both; otherwise the better of the two level-5 files.

Every run appends a line to `outputs/experiments.csv`.

### B.4 Memory (this Air: 16 GB, the preset is sized for it)

**Before starting:**
- Plug the Air in.
- Close big apps (browsers with many tabs, etc.).
- Keep `caffeinate -i` in front of every command.

**Expected peaks (estimates):**
- Step 3 (level 5), while the ranker split is built: about 10–12 GB.
- EASE at 15k tracks: about 2.7 GB for roughly a minute.

**If memory pressure turns red or swap grows in Activity Monitor during step 3:**
1. Stop it with Ctrl+C. The validation and ranker splits are saved, so little is lost.
2. Restart with smaller chunks:

```bash
caffeinate -i python -m deezer_apc run --level 5 --config configs/mac_air.yaml --set plus.chunk_playlists=1500
```

3. If it is still tight, also add `--set candidates.ease_top=10000`, and as a last resort
   `--set plus.ranker_playlists=10000`.

**Time short:** `--set plus.use_catboost=false` saves about 10 minutes in steps 3 and 4.

### B.5 Report back

After each run, copy the printed output (from the `Val-B comparison` table to the `submission:` line), plus
the time and peak memory from Activity Monitor. Then:

```bash
git add run_reports/<file>.md && git commit -m "report: ..." && git push
```

Put the report in `run_reports/` on `Kartikeya_2`. Do not commit `data/` or `outputs/`. Do not upload a CSV
without the team's go.
