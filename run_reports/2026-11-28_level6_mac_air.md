# Level 6 on MacBook Air (2026-11-28)

Branch `Kartikeya_2`, pipeline code at `d8abe21`, experiment recorded at `8e24e73`. The working tree had a local smoke-test edit. Machine was a 16 GiB MacBook Air using profile `mac_air`. The run reused validation split `1af2c75a20`, the Level 2 pools, and the Level 5 feature frames.

```sh
caffeinate -i .venv/bin/python -m deezer_apc run --level 6 --config configs/mac_air.yaml
```

The run finished in 813.1 seconds with peak RSS of 9.10 GiB. The weight search used a 516-playlist Val-A subset and chose `level3=0.0` and `level5=0.25`. Some playlists in that subset also served as early-stopping data for the source models. CatBoost was the selected ranker for each source. LightGBM selected iteration 1 for both sources.

| Val-B model | Overall | `title_only` | `title_1` | `first5` | `first10` | `title_10` | `title_25rand` |
|---|---:|---:|---:|---:|---:|---:|---:|
| Level 3 | 0.1824 | 0.0978 | 0.1591 | 0.1827 | 0.1853 | 0.1832 | 0.2841 |
| Level 5 | 0.1924 | 0.0992 | 0.1644 | 0.1939 | 0.1962 | 0.1949 | 0.2969 |
| Level 6 ensemble | 0.1924 | 0.0992 | 0.1644 | 0.1939 | 0.1962 | 0.1949 | 0.2969 |

Level 6 reached NDCG@50 of 0.2194 and Recall@50 of 0.1713 across 4,999 Val-B playlists. The ensemble tied Level 5 in every scenario. `submission_6_20261128-220918.csv` passed the separate `check-submission` command with 350,000 rows for 7,000 evaluated playlists. It is byte-for-byte identical to `submission_5_20261128-215545.csv`. The experiment is recorded in `outputs/experiments.csv`.
