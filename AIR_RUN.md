# AIR_RUN.md — MacBook Air, branch `Kartikeya_2`

Goal: an independent run of the new approach on the MacBook Air, from scratch.

- **Level 5, "Plan B":** a ranker trained on extra test-like playlists, with pair features. Candidates come
  from 12 generators, including the new **PureSVD**.
- **Level 6:** a rank-average **ensemble** of the level 3 ranker and the level 5 ranker.

Output: `outputs/submissions/submission_6_<timestamp>.csv` (350,000 rows). Decide on uploads with the team,
using Val-B.

## 1. Setup (once)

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

## 2. Runs (one at a time, Mac plugged in)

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

### Round 2 — bigger ranker training set (after runs 1–4)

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

### Round 3 — recall focus + audio study (after round 2)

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

### FINAL RUN on the Air (after round 3) — no rebuild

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

### REBUILD (after the FINAL): SASRec + related-artist candidate sources + hard negatives (~3–3.5 h)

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

### AIR FINAL-S2 — 29 Nov morning: run THIS now, instead of the FINAL / REBUILD above (~60–80 min, no rebuild)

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

### MORNING — send the final ranking to the MacBook Pro (1 min)

Every level-5 run now also writes `outputs/exports/ranks_mac_air<tag>_<time>.parquet` (path printed as
`rank export (for blend): …`). Take the file of this Air's best run (the FINAL if its VERDICT said NEW BEST,
otherwise round 2's 25k run) and AirDrop it to the MacBook Pro. The Pro blends it with its own final model
(`blend`, ~10 min); this Air's own `submission_5` stays the fallback. Write the file name you sent in the final
report.

## 3. What to check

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

## 4. Memory (this Air: 16 GB, the preset is sized for it)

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

## 5. Report back

After each run, copy the printed output (from the `Val-B comparison` table to the `submission:` line), plus
the time and peak memory from Activity Monitor. Then:

```bash
git add run_reports/<file>.md && git commit -m "report: ..." && git push
```

Put the report in `run_reports/` on `Kartikeya_2`. Do not commit `data/` or `outputs/`. Do not upload a CSV
without the team's go.
