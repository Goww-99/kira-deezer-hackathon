# Run report — level 2 re-run on current code (2026-11-28, before level_3)

```
Commit: 3f35b3b (code = dc86741, clean)   Machine: MacBook Pro M4 Pro, 24 GB   Preset: mac_m4pro
Command: caffeinate -i python -m deezer_apc run --level 2 --config configs/mac_m4pro.yaml
Result: OK   Time: 21 min 24 s   Peak RSS: 7.4 GB (first run on 6dab1c7: 12.0 GB, 24 min)
```

**Why re-run:** level 3 and `tune --level 2` need `data/cache/mac_m4pro/level2/meta.json`. The previous level-2 pools
came from 6dab1c7 and had none. That is why level_2_tune used configured weights.

## Result: identical to the first level-2 run

The refactor is behaviour-preserving on real data too. Every number below matches the 6dab1c7 run to 4 decimals:
candidate recall per generator, fixed and tuned Val-B, and per-scenario scores.

```
  model            overall    title_only       title_1        first5       first10      title_10  title_25rand
  popularity        0.0106        0.0118        0.0102        0.0118        0.0105        0.0102        0.0112
  fixed weights     0.1587        0.0949        0.1399        0.1587        0.1562        0.1618        0.2288
  tuned weights     0.1671        0.0980        0.1506        0.1655        0.1650        0.1687        0.2493
```

**Level 2 (tuned weights) on Val-B: SCORE 0.1671** · NDCG@50 0.1903 · Recall@50 0.1489 (4,999 playlists, split
`1af2c75a20`, frozen).

POOL recall: title_only 0.181 · title_1 0.348 · first5 0.370 · first10 0.379 · title_10 0.407 · title_25rand 0.533.

## Artefacts for level 3

`data/cache/mac_m4pro/level2/`:
- `cand_val.parquet` (640 MB), `cand_test.parquet` (454 MB);
- `weights.json`, `generators.json`;
- **`meta.json` = `{"split_id": "1af2c75a20", "chosen": "tuned weights"}`** ✅

Title encoder: `sentence-transformers` (94,869 titles for validation, 95,224 for test). EASE 20k: 49–50 s.

## Submission

`submission_2_20261128-180646.csv`:
- **350,000 rows = 7,000 evaluated + 0 control**. The new default `output.include_controls=false` works.
- Header byte-identical to the organisers' `example.csv`.
- `check-submission` OK. **Not uploaded.**

## Next on the run machine

1. level_3 (`run --level 3`) on these pools, starting now.
2. Then level_4.

Noted: `eaac0a2` (level 5 / "Level 3+") landed on the branch during this run. It will be run after the agreed
sequence unless the team says otherwise.
