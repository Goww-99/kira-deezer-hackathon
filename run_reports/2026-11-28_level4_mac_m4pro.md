# Run report — level_4 SASRec on real data (2026-11-28)

```
Commit: 954cc8b (code = eaac0a2, clean)   Machine: MacBook Pro M4 Pro, 24 GB   Preset: mac_m4pro
Command: caffeinate -i python -m deezer_apc run --level 4 --config configs/mac_m4pro.yaml
Result: OK   Time: 14 min 40 s   Peak RSS: 6.1 GB   Device: mps (no MPS errors; libomp fix holds)
```

Input: the same level-2 pools as level_3 (18:07 re-run, cooc_b = 2.0, split `1af2c75a20`).

## SASRec training

- Vocabulary 500,000 tracks, device **mps**. 956,357 training sequences, 1,868 steps × 3 epochs.
- Loss per epoch: **6.82 → 5.35 → 4.37** (213 s / 203 s / 217 s per epoch; 10.6 min in total).
  It is decreasing ✅, **but still falling steeply**: the model is under-trained.
- Saved to `data/cache/mac_m4pro/level4/sasrec.pt` (262 MB). No full refit was run, so the test features use this model.

## Sanity check (Val-B)

```
  model           overall    title_only       title_1        first5       first10      title_10  title_25rand
  popularity       0.0106        0.0118        0.0102        0.0118        0.0105        0.0102        0.0112
  SASRec alone     0.0504        0.0118        0.0471        0.0525        0.0503        0.0555        0.0650
```

✅ SASRec alone clearly beats popularity on every seeded scenario (4–6×). title_only is equal by design.
It is still far below the other generators: cooc alone reaches POOL recall ~0.27, and the level-2 blend scores 0.167.

SASRec features: **75.7%** of validation and **75.5%** of test candidate rows scored. The rest are outside the
500k vocabulary.

## Val-B comparison

```
  model                  overall    title_only       title_1        first5       first10      title_10  title_25rand
  level 2 blend           0.1671        0.0980        0.1506        0.1655        0.1650        0.1687        0.2493
  LightGBM                0.1799        0.0951        0.1588        0.1792        0.1802        0.1820        0.2772
  CatBoost                0.1818        0.0982        0.1606        0.1802        0.1823        0.1836        0.2801
  LightGBM + CatBoost     0.1821        0.0969        0.1607        0.1805        0.1819        0.1842        0.2810
```

**Level 4 (LightGBM + CatBoost): SCORE 0.1821** · NDCG@50 0.2071 · Recall@50 0.1624.

| Scenario | Level 3 | Level 4 | Δ |
|---|---|---|---|
| title_only | 0.0960 | 0.0969 | +0.0009 |
| title_1 | 0.1618 | 0.1607 | −0.0011 |
| first5 | 0.1810 | 0.1805 | −0.0005 |
| first10 | 0.1805 | 0.1819 | +0.0014 |
| title_10 | 0.1842 | 0.1842 | 0.0000 |
| title_25rand | 0.2797 | 0.2810 | +0.0013 |
| **overall** | **0.1819** | **0.1821** | **+0.0002** |

Rankers: LightGBM best iteration 225 (level 3: 320), CatBoost 504 (level 3: 634). `r_sasrec` is #16 in LightGBM
gain at 1.0%; `s_sasrec` is not in the top 25.

## Verdict

- Level 4 is technically above level 3 (+0.0002), but that is **within noise**. title_10, which is half the score, is
  unchanged. Per RUNNING.md, `submission_4` *may* be submitted, but it is not meaningfully better than
  `submission_3`. **Neither is uploaded**; the team decides.
- SASRec is **under-trained**: the loss was still dropping by ~1.0 per epoch. On this Mac an epoch takes ~3.5 min, so:
  - `--set sequence.epochs=10` is about 35 min of training, well under the 1.5 h cap;
  - `sequence.refit_full=true` would also train on the validation playlists for the test features.
  Expect SASRec to matter more once "SASRec alone" approaches the other generators.
- `submission_4_20261128-182716.csv`: 350,000 rows (7,000 + 0 control), `check-submission` OK.

## Sequence complete

level_1_tune → level_2_tune → (level 2 re-run) → level_3 → **level_4** are done on the run machine.

| Level | Val-B |
|---|---|
| level 1 | 0.1612 |
| level 2 | 0.1671 |
| level 3 | 0.1819 |
| level 4 | 0.1821 |

Noted on the branch: `18f3087` (tune 3 / tune 5, per-scenario model choice, LightGBM bagging) landed during this run.
Waiting for the team's go before level 5 or the new tune commands.
