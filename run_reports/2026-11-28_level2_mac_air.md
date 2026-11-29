# Level 2 on MacBook Air (2026-11-28)

Branch `Kartikeya_2`, commit `d8abe21` with a local smoke-test edit, 16 GiB MacBook Air, profile `mac_air`. Validation split `1af2c75a20` matches the M4 Pro reference.

```sh
caffeinate -i .venv/bin/python -m deezer_apc run --level 2 --config configs/mac_air.yaml
```

The run finished in 1,251.2 seconds with peak RSS of 9.72 GiB. The multilingual MiniLM sentence encoder and all ten candidate generators ran. The run saved the validation and test candidate pools for Level 6.

| Val-B model | Overall | `title_only` | `title_1` | `first5` | `first10` | `title_10` | `title_25rand` |
|---|---:|---:|---:|---:|---:|---:|---:|
| Popularity | 0.0106 | 0.0118 | 0.0102 | 0.0118 | 0.0105 | 0.0102 | 0.0112 |
| Fixed weights | 0.1597 | 0.0949 | 0.1412 | 0.1581 | 0.1590 | 0.1622 | 0.2325 |
| Tuned weights | 0.1709 | 0.0980 | 0.1526 | 0.1717 | 0.1712 | 0.1728 | 0.2516 |

The tuned blend reached NDCG@50 of 0.1943 and Recall@50 of 0.1525 across 4,999 Val-B playlists. Its score was 0.0038 higher than the M4 Pro reference of 0.1671. The Air preset uses `cooc_b=3.0` and `ease_top=15000`.

Pool recall in scenario order was 0.1808, 0.3477, 0.3732, 0.3827, 0.4093 and 0.5383. Exact title matching had the highest individual recall for `title_only` at 0.1517, followed by the sentence encoder at 0.1242.

`submission_2_20261128-205759.csv` passed validation with 350,000 rows for 7,000 evaluated playlists. The experiment is recorded in `outputs/experiments.csv`.
