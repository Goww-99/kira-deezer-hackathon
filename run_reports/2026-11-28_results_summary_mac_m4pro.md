# Results summary — run machine, 2026-11-28 20:15

Machine: MacBook Pro M4 Pro, 24 GB · preset `mac_m4pro` · validation split `1af2c75a20` (Val-B 4,999 playlists) ·
code at `c845a08`.

## Submission handed to the team for upload

**`outputs/submissions/submission_level5.csv`** (on the run machine): level 5, **Val-B 0.1937**.

- Copy of `submission_5_20261128-201034.csv` (byte-identical) with the header from the organisers' `example.csv`.
- 350,000 rows = the 7,000 test playlists only (no control playlists); 50 distinct tracks per playlist, ranks 1–50;
  no seed tracks; every `track_id` in the metadata.
- LF line endings, no quotes, no BOM. `check-submission` OK.
- Upload is done by the user. The leaderboard score is to be recorded next to Val-B 0.1937.

## Val-B by level (full Val-B unless noted)

| Run | Commit (code) | Val-B | title_only | title_1 | first5 | first10 | title_10 | title_25rand | Report |
|---|---|---|---|---|---|---|---|---|---|
| level 1 | a52984a | 0.1612 | 0.0948 | 0.1493 | 0.1630 | 0.1609 | 0.1642 | 0.2239 | M1-M3 |
| level 2 | 6dab1c7 / dc86741 | 0.1671 | 0.0980 | 0.1506 | 0.1655 | 0.1650 | 0.1687 | 0.2493 | M4 level2, level2 re-run |
| level 3 | eaac0a2 | 0.1819 | 0.0960 | 0.1618 | 0.1810 | 0.1805 | 0.1842 | 0.2797 | level3 |
| level 4 (SASRec 3 ep.) | eaac0a2 | 0.1821 | 0.0969 | 0.1607 | 0.1805 | 0.1819 | 0.1842 | 0.2810 | level4 |
| tune 3 best (rank_xendcg) | 18f3087 | 0.1826 | 0.0981 | 0.1637 | 0.1811 | 0.1815 | 0.1847 | 0.2792 | tune3 |
| **level 5** | **d4ceb2d** | **0.1937** | **0.0988** | **0.1654** | **0.1933** | **0.1982** | **0.1963** | **0.3011** | **level5** |

Tuning on the 4,000-playlist subsample (not comparable with the rows above):

| Tune | Result |
|---|---|
| level_1_tune | best `cooc_b=3.0` (+0.0045), now in the preset |
| level_2_tune | inconclusive: ran with configured weights; every variant within noise |

## Status of the requested sequence (level_5 → level_5_tune → level_4_tune)

| Step | Status |
|---|---|
| level_5 | ✅ done, Val-B 0.1937 (76 min, peak 8.4 GB); report `2026-11-28_level5_mac_m4pro.md` |
| level_5_tune | ⏹ **stopped by the user** about 1 minute after starting (20:12). No variant finished, nothing logged. Level-5 feature frames are intact in `data/cache/mac_m4pro/level5/`, so a restart reuses them |
| level_4_tune | not started |

## Open issues for the team

1. **Level-5 LightGBM: best iteration 1** (88% of its gain on `blend`).
   - Averaging it with CatBoost costs ~0.006 (0.1873 against 0.1935); `per_scenario` avoided that in this run.
   - Suspect: `rank_xendcg` on level-5 rows / early stopping. `tune --level 5` (lambdarank variant) would confirm it.
   - Fixing it may add on top of 0.1937.
2. **Pools for levels 2–4 were built with `cooc_b=2.0`.** Level 5 used the current preset, `cooc_b=3.0`.
3. **SASRec is under-trained** (loss still falling at 3 epochs). tune 4 (6 / 10 epochs) is not run yet.
4. **Brittle test:** `tests/test_pipelines_smoke.py::test_level5_end_to_end` fails on this Mac (pair features not in
   the importance top-N on synthetic data). The real level-5 run has them in its top 25. 296/297 pass.

## Environment notes (run machine)

- Data: `Dataset/` (extracted tars) linked as `data/raw`. `.venv` uses Python 3.13 with extras `dev,text,rank,seq`.
- OpenMP fix in place: `torch/lib/libomp.dylib` → `/opt/homebrew/opt/libomp/lib/libomp.dylib`; the original is kept as
  `.torch-original`. Reinstalling torch undoes it.
