# Round 2 on MacBook Air (2026-11-29)

The runs started from `a45a026` with a local Level 6 check for missing feature files. Both used the `mac_air` profile and frozen split `1af2c75a20` (4,999 Val-B playlists).

## 25k Level 5

```sh
caffeinate -i .venv/bin/python -m deezer_apc run --level 5 --config configs/mac_air.yaml \
  --set plus.tag=_r25k --set plus.ranker_playlists=25000 --set plus.ranker_seed=8
```

Elapsed time was 1h 18m 29s, with 7.51 GiB peak RSS. Ranker split `f66c633276` yielded 2,901,284 sampled training rows. LightGBM used `lambdarank` and selected iteration 456 in 77 seconds. CatBoost selected iteration 998 in 835 seconds.

| Val-B model | Overall | `title_only` | `title_1` | `first5` | `first10` | `title_10` | `title_25rand` |
|---|---:|---:|---:|---:|---:|---:|---:|
| Blend | 0.1706 | 0.0995 | 0.1505 | 0.1713 | 0.1704 | 0.1729 | 0.2511 |
| LightGBM | 0.1932 | 0.0968 | 0.1661 | 0.1923 | 0.1966 | 0.1963 | 0.3002 |
| CatBoost | 0.1932 | 0.0981 | 0.1643 | 0.1923 | 0.1983 | 0.1956 | 0.3018 |
| LightGBM + CatBoost | 0.1939 | 0.0973 | 0.1657 | 0.1946 | 0.1989 | 0.1963 | 0.3017 |
| Per-scenario choice | 0.1940 | 0.0995 | 0.1657 | 0.1946 | 0.1983 | 0.1963 | 0.3017 |

The selected model scored **0.19402**, up 0.00159 from the previous best of 0.19243. NDCG@50 was 0.22151 and Recall@50 was 0.17260. The pipeline validated `submission_5_20261129-001133.csv` with 350,000 rows for 7,000 evaluated playlists.

## Level 6 ensemble

```sh
caffeinate -i .venv/bin/python -m deezer_apc run --level 6 --config configs/mac_air.yaml
```

The run reused the two Level 5 feature caches and finished in 30m 13s with 7.21 GiB peak RSS. Weight selection used 2,501 Val-A playlists and assigned 0.25 to the 15k source and 0.75 to the 25k source. The weight-selection subset also contributed to source early stopping and per-scenario model selection.

| Val-B model | Overall | `title_only` | `title_1` | `first5` | `first10` | `title_10` | `title_25rand` |
|---|---:|---:|---:|---:|---:|---:|---:|
| 15k Level 5 | 0.1927 | 0.0987 | 0.1654 | 0.1933 | 0.1939 | 0.1956 | 0.2989 |
| 25k Level 5 | 0.1940 | 0.0995 | 0.1657 | 0.1946 | 0.1983 | 0.1963 | 0.3017 |
| Level 6 ensemble | 0.1942 | 0.0998 | 0.1654 | 0.1944 | 0.1989 | 0.1965 | 0.3014 |

The ensemble scored **0.19415**, a gain of 0.00013 over the 25k source. NDCG@50 was 0.22167 and Recall@50 was 0.17271. A separate `check-submission` verified `submission_6_20261129-005423.csv` with 350,000 rows for 7,000 evaluated playlists.
