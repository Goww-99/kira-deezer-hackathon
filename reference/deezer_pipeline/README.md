# Deezer playlist continuation: 4-notebook pipeline

Four notebooks, one per level of the plan. Each one ends by writing its own submission file.
Run them in order; each later notebook reuses what the earlier ones cached.

| # | Notebook | Adds | Writes | Target time |
|---|---|---|---|---|
| 1 | `1_baseline.ipynb` | Validation split, metric, popularity + exact title + co-occurrence | `submissions/submission_1.csv` | hour 4 |
| 2 | `2_modern_ensemble.ipynb` | EASE/SANSA, damped item/user kNN, embedding kNN, multilingual titles, tuned blend | `submissions/submission_2.csv` + candidate pools for 3 | hour 10 |
| 3 | `3_learned_ranker.ipynb` | Ranker features, LightGBM LambdaRank + CatBoost YetiRank, rank averaging | `submissions/submission_3.csv` | hour 15 |
| 4 | `4_sequence_model.ipynb` | SASRec Transformer as extra scout and features, rankers retrained | `submissions/submission_4.csv` | hour 18 (GPU) |

Each notebook has a matching guide for coding agents: `1_GUIDE.md` to `4_GUIDE.md`.

## Folder layout

```
deezer_pipeline/
├── 1_baseline.ipynb ... 4_sequence_model.ipynb
├── 1_GUIDE.md ... 4_GUIDE.md
├── deezer_lib/            shared code (edit here, not in four places)
│   ├── common.py          Config, data loading, validation split, metric, submission writer
│   ├── generators.py      candidate scouts, candidate builder, z-score blend, weight tuning
│   ├── features.py        ranker features
│   ├── ranking.py         LightGBM / CatBoost training, rank averaging
│   └── sasrec.py          SASRec Transformer
├── dataset/               put the downloaded data here (download-datasets.py --output dataset)
├── cache/quick|full/      created automatically: cached data, validation split, pools, experiments.csv
└── submissions/           created automatically
```

## Quick start

```bash
pip install -r requirements.txt
python3 download-datasets.py --output dataset --include-audio
jupyter lab            # open 1_baseline.ipynb, run all
```

1. Run every notebook first with `quick=True` (default): a sample, a few minutes each, to catch errors.
2. Set `quick=False` in the config cell and run again for real submissions.
3. Check `cache/<quick|full>/experiments.csv` after each notebook: it is the team score sheet
   (Val-B score per scenario for every run).

## Rules that keep scores honest

- Every notebook uses the same cached validation split (`cache/<tag>/validation.pkl`). Delete it only if you
  deliberately change the split, and then re-run all notebooks.
- Decide with **Val-B**, not with the public leaderboard (the final ranking uses the hidden part of the test).
- Submissions must have 350,000 rows: 7,000 playlists × 50 distinct tracks, none of the given tracks.
  `write_submission` checks this automatically.

## Tested

All four notebooks were executed end to end on a synthetic dataset with the same schema (quick mode, CPU).
On the real data, expect to adjust memory-related settings (`n_cand`, `n_val`, `max_neg`, `ease_top`).
