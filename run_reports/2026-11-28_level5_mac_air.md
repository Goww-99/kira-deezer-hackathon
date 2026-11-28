# Level 5 on MacBook Air (2026-11-28)

Branch `Kartikeya_2`, pipeline code at `d8abe21`, experiment recorded at `8e24e73` after the validation and Level 2 report commit. The working tree had a local smoke-test edit. Machine was a 16 GiB MacBook Air using profile `mac_air`.

```sh
caffeinate -i .venv/bin/python -m deezer_apc run --level 5 --config configs/mac_air.yaml
```

The run finished in 3,464.6 seconds with peak RSS of 8.78 GiB. Validation split `1af2c75a20` was reused, and ranker split `8c035734c0` supplied 1,743,000 sampled rows from 15,000 playlists. All 12 generators ran. PureSVD used 150,000 tracks and 128 factors. Its recall on seeded scenarios ranged from 0.1008 to 0.1696. Pool recall in scenario order was 0.1815, 0.3570, 0.3919, 0.3973, 0.4208 and 0.5527, higher than this Air's Level 2 in every scenario.

| Val-B model | Overall | `title_only` | `title_1` | `first5` | `first10` | `title_10` | `title_25rand` |
|---|---:|---:|---:|---:|---:|---:|---:|
| Blend | 0.1701 | 0.0997 | 0.1496 | 0.1717 | 0.1712 | 0.1718 | 0.2504 |
| LightGBM | 0.1726 | 0.0979 | 0.1474 | 0.1761 | 0.1751 | 0.1766 | 0.2471 |
| CatBoost | 0.1924 | 0.0992 | 0.1644 | 0.1939 | 0.1962 | 0.1949 | 0.2969 |
| LightGBM + CatBoost | 0.1859 | 0.0993 | 0.1606 | 0.1853 | 0.1881 | 0.1894 | 0.2795 |
| Per-scenario choice | 0.1924 | 0.0992 | 0.1644 | 0.1939 | 0.1962 | 0.1949 | 0.2969 |

CatBoost was chosen in every scenario. It reached NDCG@50 of 0.2194 and Recall@50 of 0.1713 on 4,999 Val-B playlists. Its score was 0.0098 above the M4 Pro Level 3 reference of 0.1826. CatBoost's best iteration was 907 after 472 seconds of training. LightGBM's best iteration was 1. The blend accounted for 88.0% of LightGBM gain, with `same_album_last`, `co_max`, `co_sum_norm` and `co_share` among the top ten.

`submission_5_20261128-215545.csv` passed validation with 350,000 rows for 7,000 evaluated playlists. The feature frames were saved for Level 6, and the experiment is recorded in `outputs/experiments.csv`.
