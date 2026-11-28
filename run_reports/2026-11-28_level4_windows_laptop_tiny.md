# Level 4 local run (2026-11-28)

The `Kartikeya` branch was updated to `5cd9b85` before this run. The local Windows preset used 30,000 sampled training playlists, 1,000 validation playlists, TF-IDF titles, no audio, and CPU training. The frozen validation split was `93146de9c6`, with 499 Val-B playlists. These results are comparable to the earlier `laptop_tiny` Level 3 runs on that split, not to the full-data Mac results.

```powershell
.\.venv\Scripts\python.exe -m deezer_apc run --level 4 --config configs/laptop_tiny.yaml --set data.raw_dir=../dataset --set data.duckdb_threads=2 --set data.duckdb_memory_limit=4GB
```

The run completed. SASRec trained on 27,038 sequences with a 120,243-track vocabulary for five CPU epochs. Loss fell from 7.5766 to 6.7739. SASRec scored 63.5% of validation candidate rows and 63.3% of test candidate rows.

| Model on Val-B | Challenge score | NDCG@50 | Recall@50 |
| --- | ---: | ---: | ---: |
| Level 2 blend | 0.09892 | 0.11492 | 0.08682 |
| Level 3 default LightGBM (prior run) | 0.10620 | 0.12306 | 0.09341 |
| Level 4 LightGBM with SASRec features | 0.10642 | 0.12303 | 0.09376 |

The Level 4 gain over Level 3 is 0.00022 in challenge score and 0.00035 in recall. SASRec alone scored 0.0080, below the popularity baseline of 0.0109. The sequence signal is weak in this sampled run. LightGBM selected the Level 4 model and stopped at iteration 96. `s_sasrec` accounted for 2.81% of reported feature gain and `r_sasrec` for 1.72%.

The generated submission passed the repository validator with 350,000 rows for 7,000 evaluated playlists and no control playlists. The local output is `outputs/submissions/submission_4_20261128-173644.csv`. The trained model is in `data/cache/laptop_tiny/level4/sasrec.pt`. Both paths are ignored by Git. The metrics are also recorded in `outputs/experiments.csv` on the local machine.

No full-data Level 4 result was measured on this machine. The tiny preset's small training sample and CPU setting were used because it is the repository's Windows laptop profile.
