# Run report — M4 level 2 ensemble on real data (2026-11-28)

```
Commit: 6dab1c7 (clean apart from .gitignore + /Dataset/)   Machine: MacBook Pro M4 Pro, 24 GB   Preset: mac_m4pro
Command: caffeinate -i python -m deezer_apc run --level 2 --config configs/mac_m4pro.yaml
Result: OK   Time: 23 min 57 s   Peak RSS: 12.0 GB (no swap)
Extras installed: .[dev,text] (sentence-transformers 6.3.0, torch 2.15.0, MPS available)
```

`submission_2_20261128-160324.csv`: 356,400 rows (7,000 evaluated + 128 control). `check-submission` OK. **Not uploaded.**

## Stage timings

| Stage | Time | RSS |
|---|---|---|
| Load dataset (cache v3 rebuild, audio streamed + projected) | 140 s | 7.1 GB |
| Title encoder: `sentence-transformers` over 94,869 titles (not the TF-IDF fallback) | ~1 min | |
| EASE on 20,000 tracks, λ 500 | 49 s | 3.5 GB |
| Validation candidates, 10,000 playlists | 465 s (~47 ms each) | |
| Tune blend weights on Val-A | 207 s | 4.8 GB |
| Test refit + 7,128 candidates + submission | 449 s | 3.9 GB |

## Candidate recall (all validation playlists)

```
                 pop   title  title_enc    cooc  item_knn  user_knn    ease     emb   audio  artist    POOL
title_only    0.0097  0.1517     0.1243  0.0000    0.0000    0.0000  0.0000  0.0000  0.0000  0.0000  0.1808
title_1       0.0096  0.1458     0.1249  0.2167    0.1337    0.1887  0.0628  0.0889  0.0207  0.0537  0.3476
first5        0.0093  0.0000     0.0000  0.2752    0.1993    0.2630  0.1213  0.1172  0.0273  0.0949  0.3703
first10       0.0084  0.0000     0.0000  0.2741    0.2031    0.2600  0.1180  0.1099  0.0261  0.1031  0.3794
title_10      0.0081  0.1424     0.1152  0.2724    0.2066    0.2616  0.1283  0.1104  0.0280  0.1045  0.4072
title_25rand  0.0096  0.1462     0.1205  0.3632    0.3287    0.3413  0.1891  0.1367  0.0310  0.2064  0.5325
```

POOL is above level 1 in every scenario (level 1: 0.117 / 0.220 / 0.212 / 0.207 / 0.240 / 0.300). For title_10 it rose from 0.240 to 0.407.

## Val-B (4,999 playlists, split `1af2c75a20`, frozen)

```
  model           overall  title_only  title_1  first5  first10  title_10  title_25rand
  popularity       0.0106      0.0118   0.0102  0.0118   0.0105    0.0102        0.0112
  fixed weights    0.1587      0.0949   0.1399  0.1587   0.1562    0.1618        0.2288
  tuned weights    0.1671      0.0980   0.1506  0.1655   0.1650    0.1687        0.2493
  level 1 (ref.)   0.1612      0.0948   0.1493  0.1630   0.1609    0.1642        0.2239
```

**Level 2 (tuned): SCORE 0.1671** · NDCG@50 0.1903 · Recall@50 0.1489. That is +0.0059 over level 1, and every scenario improves. The largest gain is title_25rand (+0.025); title_10 gains +0.0045.

## Checks against RUNNING.md §4

| Check | Result |
|---|---|
| Split frozen, same id `1af2c75a20` | ✅ |
| POOL above level 1 in every scenario | ✅ |
| `title_enc` the strongest column for `title_only` | ❌ 0.124, against 0.152 for exact `title` |
| Chosen blend beats level 1 overall (0.1612) | ✅ 0.1671 |
| Title encoder line | ✅ `sentence-transformers` |
| Submission OK; pools saved in `data/cache/mac_m4pro/level2/` | ✅ `cand_val/test.parquet`, `weights.json`, `generators.json` |

## Observations and suggestions

1. **The ranker is now the lever.** POOL recall on title_10 is 0.41, but Recall@50 is only 0.15: the blend leaves most found tracks below rank 50. A level 1 test with `n_cand=300` showed the same thing. POOL went from 0.240 to 0.353, but the blend score only moved from 0.1612 to 0.1617.
2. **`title_enc` is below exact title on `title_only`.** Ideas: tune `title_k` / `title_min_sim`, or keep both title generators in the `title_only` blend (weights.json already does that).
3. **EASE is weak** (0.13 on title_10), probably because it is capped at `ease_top=20000`. There is headroom on the Mac (peak 12 GB of 24 GB), so 40,000 is worth a try.
4. **Audio adds little** (0.03 recall), as the 2018 results predicted.
5. **Level 1 tuning from my own sweep** (frozen split; chosen on Val-A, reported on Val-B; superseded by `tune`):
   - Title weight 0.3 is best for `default`; 0.6 and 1.0 hurt.
   - Default pop weight 0 instead of 0.05: Val-B 0.1616 against 0.1607.
   - `cooc_a = 0.8`: Val-A 0.1635, Val-B 0.1618 (default 0.5: 0.1615 / 0.1606).
   - `cooc_a = 0.3`: no gain.
6. **One test fails on this machine only:** `tests/test_config.py::test_paths_do_not_depend_on_working_directory`. `anchor_paths` uses `.resolve()`, which follows the `data/raw -> ../Dataset` symlink, so `raw_dir` resolves to `.../Dataset`. Loading still works. `os.path.normpath(root / p)` keeps the link name. 260/261 tests pass.
7. **`.gitignore`:** the run machine keeps the extracted download in `/Dataset/` (linked as `data/raw`). Consider adding `/Dataset/` upstream.

## Upload file (prepared 16:10, not uploaded yet)

`outputs/submissions/submission_level2.csv` on the run machine is level 2, Val-B 0.1671, rebuilt from the
organisers' template `example.csv`:
- header `playlist_id,rank,track_id`, byte-identical to the template;
- LF line endings, no BOM, no quotes, final newline;
- **350,000 rows = the 7,000 test playlists only.** The 128 optional control playlists are removed so the row
  count matches rules.md exactly;
- every rule re-checked independently: all 7,000 test ids, 50 distinct tracks with ranks 1–50 per playlist, no
  seed tracks, every `track_id` in the metadata. `check-submission` OK.

Suggestion: give `write_submission` an option to leave out control playlists (e.g. `output.include_controls`),
so the upload file comes straight out of `run`.

## Next on the run machine

`2ebc450` (M5, level 3 ranker) is now on the branch. Its results will follow in a separate report.
