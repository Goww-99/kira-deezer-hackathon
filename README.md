# Kira · Deezer Playlist Continuation

**Team Kira — Unaite × Deezer Hackathon 2026, Data Challenge.**
Given a playlist's title and (some of) its first tracks, recommend the 50 tracks most likely to complete it.

<p>
<img alt="Val-B 0.2004" src="https://img.shields.io/badge/Val--B-0.2004-a238ff">
<img alt="NDCG@50 0.2279" src="https://img.shields.io/badge/NDCG%4050-0.2279-6c47ff">
<img alt="Recall@50 0.1788" src="https://img.shields.io/badge/Recall%4050-0.1788-6c47ff">
<img alt="tests 381 passed" src="https://img.shields.io/badge/tests-381%20passed-2ea44f">
<img alt="python 3.11+" src="https://img.shields.io/badge/python-3.11%2B-3776ab">
</p>

| | |
|---|---|
| **Task** | 7,000 test playlists in 6 scenarios (title only → title + 25 random tracks); rank 50 new tracks each |
| **Metric** | harmonic mean of NDCG@50 and Recall@50 |
| **Final submission** | FINAL B two-stage ranker + album-mate injection v3 — **Val-B 0.2004** (frozen split `1af2c75a20`, 4,999 playlists) |
| **Hardware** | one MacBook Pro M4 Pro (24 GB) + one MacBook Air, CPU + Apple GPU (MPS); no cloud |

---

## How it works

```mermaid
flowchart LR
    subgraph DATA["1 · Data"]
        A[("1M training playlists<br/>8.25M tracks<br/>text + audio embeddings")]
    end
    subgraph RETRIEVE["2 · Candidates (recall)"]
        G1[popularity] & G2["title match<br/>+ sentence encoder"] & G3["co-occurrence<br/>RP3beta"] & G4["item / user kNN<br/>EASE · PureSVD"] & G5["embedding / audio kNN<br/>artist"]
        P["pool: ~200 candidates<br/>per playlist"]
        G1 & G2 & G3 & G4 & G5 --> P
    end
    subgraph RANK["3 · Ranking (precision)"]
        F["ranker features<br/>generator scores, ranks,<br/>SASRec, album / artist,<br/>transitions"]
        M["LightGBM ×3 · CatBoost ×2<br/>+ 3 zoo models"]
        C["per-scenario model choice"]
        F --> M --> C
    end
    subgraph POST["4 · Post-processing"]
        I["album-mate injection v3"]
    end
    A --> RETRIEVE --> P --> F
    S[["SASRec (transformer)<br/>trained on MPS"]] --> F
    C --> I --> O[/"submission.csv<br/>7,000 × 50"/]
```

1. **Candidates.** Twelve generators each propose tracks; their scores are z-scored and blended into a pool of
   about 200 candidates per playlist (pool recall 0.18 for title-only, up to 0.55 with 25 seeds).
2. **Features.** Every (playlist, candidate) pair gets a feature row: each generator's score and rank, how many
   generators agree, a **SASRec** next-track score, album / artist affinity, popularity ranks within the artist and
   album, and seed→candidate transition counts ("late features").
3. **Ranking.** LambdaRank LightGBM and YetiRank CatBoost models, trained on 45,000 held-out training playlists
   (5.2M rows), are bagged; for each scenario the best model or average is chosen on held-out Val-A playlists.
4. **Album-mate injection.** Tracks from the seeds' albums that the pool never contained are inserted at a tuned
   rank (rule `album (3, 12, 5)` + `album_last2` / `album_last3`), chosen on Val-A and confirmed on Val-B.

Validation never leaks: generators that score validation playlists are fitted on training *minus* the validation
split, and every choice is made on Val-A before it is measured on Val-B.

## Results

Val-B on the frozen split (4,999 playlists). Every number comes from a run report in [`run_reports/`](run_reports/).

| Step | Val-B | Δ | What changed |
|---|---:|---:|---|
| Level 1 — popularity + co-occurrence blend | 0.1612 | | baseline |
| Level 2 — 10-generator ensemble | 0.1671 | +0.0059 | kNN, EASE, embeddings, title encoder |
| Level 3 — learned ranker | 0.1819 | +0.0148 | LightGBM on generator features |
| Level 5 — ranker on 30k extra playlists | 0.1937 | +0.0118 | more training rows, pair features, RP3beta |
| + SASRec features | 0.1951 | +0.0014 | transformer next-track scores |
| FINAL B — 45k playlists, PureSVD, late features, bagging | 0.1977 | +0.0026 | album / artist / transition features |
| Album-mate injection v1 | 0.1997 | +0.0020 | new candidates from the seeds' albums |
| **Album-mate injection v3 (final)** | **0.2004** | +0.0007 | + albums of the last seeds |

Per scenario (final): title_only 0.0996 · title_1 0.1689 · first5 0.1980 · first10 0.2005 · title_10 0.2043 ·
title_25rand 0.3168.

**What did not help** (each measured on Val-B, kept in the reports): a bigger candidate pool, a stage-2 reranker
(+0.0003 out of fold, −0.0001 on Val-B), more models in the zoo, blending runs that share features (+0.0003), and ten
post-hoc "recall plugins" (none above +0.0001).

## Reproduce the final submission

Requires the challenge data (team download code) and ~24 GB RAM. Times are for the M4 Pro.

```bash
# 1. environment (Python 3.11+)
brew install libomp                                   # LightGBM on macOS
python3 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev,rank,text,seq]"

# 2. data -> data/raw (links expire after 3 h)
python3 download-datasets.py --output data/raw --include-audio   # organisers' script
python -m deezer_apc validate-data --config configs/mac_m4pro.yaml
python -m deezer_apc build-split   --config configs/mac_m4pro.yaml        # frozen split 1af2c75a20

# 3. FINAL B: candidates, features, SASRec, rankers, test predictions (several hours from scratch)
python -m deezer_apc run --level 5 --config configs/mac_m4pro.yaml \
  --set plus.tag=_final \
  --set "plus.generators=[pop, title, title_enc, cooc, item_knn, user_knn, ease, emb, audio, artist, rp3, svd]" \
  --set plus.ranker_playlists=45000 \
  --set ranking.lgbm_bag=3 --set ranking.catboost_bag=2 --set ranking.catboost_iterations=2000 \
  --set "ranking.zoo=[{lgbm_truncation_level: 200}, {catboost_loss: QuerySoftMax}, {lgbm_objective: binary}]" \
  --set data.audio_center=true --set plus.late_features=true
#    -> outputs/exports/ranks_mac_m4pro_final_<time>.parquet   (top 300 per playlist, Val-B 0.1977)

# 4. album-mate injection v3 (~12 min) -> outputs/submissions/submission_inject_<time>.csv
python scripts/inject_mates.py --config configs/mac_m4pro.yaml \
  --input outputs/exports/ranks_mac_m4pro_final_<time>.parquet \
  --sources album,album_last2,album_last3 --fixed album=3,12,5

# 5. check the file (350,000 rows, 50 distinct new tracks per playlist)
python -m deezer_apc check-submission --config configs/mac_m4pro.yaml outputs/submissions/submission_inject_<time>.csv
```

Each run prints a Val-B table and a `VERDICT` line, and appends to `outputs/experiments.csv`.
A full walk-through with what to check at each step is in [ORCHESTRATION.md](ORCHESTRATION.md).

### Quick check without the real data

```bash
pytest -q            # 381 tests, ~1 min: every CLI command end to end on generated synthetic data
ruff check . && ruff format --check .
```

## Repository layout

```
src/deezer_apc/
  domain/        scenarios, types, artist affinity          (no I/O)
  data/          parquet loading, catalogue, int8 embeddings, cache
  validation/    frozen validation split (Val-A / Val-B)
  evaluation/    NDCG@50, Recall@50, score, reports
  candidates/    12 generators + pool builder and blend
  features/      ranker, pair, artist and late features
  ranking/       LightGBM / CatBoost rankers, bagging, model zoo
  sequence/      SASRec (PyTorch, MPS)
  submission/    CSV writer and checker
  pipelines/     levels 1-5, tuning, stage 2, blend of exports
  cli.py         python -m deezer_apc <command>
scripts/         inject_mates.py (final step), album_check, recall_battle + plugins, rerank_export
configs/         base.yaml (every setting documented) + machine presets
notebooks/       one notebook per level (call pipelines/ only)
tests/           381 tests on synthetic data, incl. architecture checks
run_reports/     every real-data run: command, Val-B table, verdict, time, memory
reference/       challenge page and the original prototype (read-only)
```

Layers only import to the left: `domain ← data / evaluation / validation ← candidates / features / ranking /
sequence / submission ← pipelines ← cli / notebooks` (enforced by `tests/test_architecture.py`).

| Preset | Machine | Use |
|---|---|---|
| `configs/mac_m4pro.yaml` | MacBook Pro M4 Pro, 24 GB | all full runs, final submission |
| `configs/mac_air.yaml` | MacBook Air | parallel experiments (smaller ranker split) |
| `configs/laptop_tiny.yaml` | 8 GB laptop | tests and smoke runs only |
| `configs/colab_gpu.yaml` | Colab T4 | SASRec training |

## Documents

| File | Contents |
|---|---|
| [HANDOVER.md](HANDOVER.md) | task, data, architecture and build order (source of truth) |
| [ORCHESTRATION.md](ORCHESTRATION.md) | how the two run machines worked: rules, timeline, every command and what to check |
| [rules.md](rules.md) | hackathon rules |
| [AGENT_STRATEGIES.md](AGENT_STRATEGIES.md) | how we worked with coding agents |
| [run_reports/](run_reports/) | 40+ run reports, one per real-data run, named by date |

## Team

Kartikeya Shaha · Trisha Dandapat · Gowtham Vinayagamurthy
