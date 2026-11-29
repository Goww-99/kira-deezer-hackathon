# Run report — tune 4 (SASRec settings) on real data (2026-11-28)

```
Commit: 9436a7b (code = ea11873, clean)   Machine: MacBook Pro M4 Pro, 24 GB   Preset: mac_m4pro
Command: caffeinate -i python -m deezer_apc tune --level 4 --config configs/mac_m4pro.yaml
Result: OK   Time: 1 h 38 min   Peak RSS: 9.5 GB   Device: mps (no errors)
Ranker objective in effect: rank_xendcg. This run started before c4be3cf switched the preset to lambdarank.
```

Input: the level-2 pools (cooc_b = 2.0, split `1af2c75a20`) plus level-3 features, computed once. Full Val-B, so the
results are comparable with level 4 (0.1821). No submission written; presets not edited.

## Table (Val-B, best first)

```
  model                   overall    title_only       title_1        first5       first10      title_10  title_25rand
  sequence.epochs=10       0.1847        0.0982        0.1620        0.1825        0.1872        0.1873        0.2813
  sequence.epochs=6        0.1823        0.0981        0.1598        0.1814        0.1843        0.1840        0.2807
  sequence.dim=256         0.1820        0.0980        0.1607        0.1814        0.1815        0.1840        0.2801
  current settings         0.1818        0.0982        0.1606        0.1802        0.1823        0.1836        0.2801
  sequence.target=next     0.1818        0.0988        0.1616        0.1800        0.1822        0.1834        0.2795
```

**Model behind each row:**

| Variant | Train time | Final loss | SASRec alone | LightGBM (best it.) | CatBoost (best it.) | LGBM + Cat | per-scenario | chosen |
|---|---|---|---|---|---|---|---|---|
| **epochs=10** | 34 min | **2.78** | **0.1111** | 0.1837 (154) | 0.1838 (526) | **0.1847** | 0.1843 | LGBM + Cat |
| epochs=6 | 21 min | 3.23 | 0.0934 | 0.1651 (**1**) | 0.1823 (525) | 0.1768 | 0.1823 | CatBoost |
| dim=256 | 22 min | 4.13 | 0.0572 | 0.1651 (**1**) | 0.1819 (604) | 0.1760 | 0.1820 | per-scenario |
| current (3 ep., reused) | 0 | 4.37 | 0.0504 | 0.1651 (**1**) | 0.1818 (504) | 0.1760 | 0.1815 | CatBoost |
| target=next | 10 min | 3.56 * | 0.0649 | 0.1651 (**1**) | 0.1818 (440) | 0.1759 | 0.1815 | CatBoost |

\* `target=next` optimises a different objective, so its loss is not comparable with the others.

The best iteration in brackets comes from the log, in variant order. Popularity alone scores 0.0106.

SASRec models saved in `data/cache/mac_m4pro/level4/`: `sasrec.pt` (3 epochs) plus 4 × `sasrec_<hash>.pt`.

## Reading

1. **`epochs=10` is a clear winner: 0.1847 against 0.1818 (+0.0029, above the +0.002 bar in RUNNING.md).**
   - SASRec alone more than doubles: 0.0504 → 0.1111. More epochs pay off directly.
   - Every seeded scenario improves: first10 +0.0049, title_10 +0.0037, first5 +0.0023, title_25rand +0.0012.
   - Loss per epoch: 7.03, … 3.51 (epoch 5), 3.06, 2.92, 2.82, 2.78. The curve flattens over the last 3 epochs, so
     10 is near the useful limit at dim 128.
   - **Suggestion:** set `sequence.epochs: 10` and `run --level 4`. The tuned model is reused, so this takes ~5 min.
2. **`rank_xendcg` stalls LightGBM at level 4 too.** Best iteration is 1 in 4 of 5 variants (457k rows). There,
   LightGBM alone scores 0.1651, *below* the blend (0.1671), and averaging costs ~0.006.
   - The only exception is epochs=10 (iteration 154), presumably because its SASRec feature is strong enough to split on.
   - This matches tune 5. **c4be3cf (preset → lambdarank) is the right fix, and it applies to levels 3–4 as well**,
     not just level 5.
   - Re-running level 4 with lambdarank + epochs=10 should be ≥ 0.1847, since LightGBM would then contribute
     in every scenario.
3. **`dim=256` does not help:** loss 4.13 after 3 epochs, twice the time per epoch, SASRec alone 0.057.
   **`target=next` does not help either:** SASRec alone 0.065 against 0.050, overall equal. Keep `target=future`, dim 128.
4. **Context:**
   - level 4 + epochs=10 (0.1847) is still below **level 5 (0.1937)**;
   - `bae13ba` (optional SASRec features in level 5) is the natural next step: the 10-epoch SASRec could be fed into
     level 5;
   - not run, per the user's instruction to stop after this tune.

## Status

The requested flow is complete on the run machine: level_5 (0.1937) → level_5_tune (lambdarank fix) → level_4_tune
(epochs=10). **Stopped by the user's instruction; nothing else is running.** Not run yet:
- level 6 (`Kartikeya_2`);
- level 4 with epochs=10 + lambdarank;
- level 5 with `plus.sasrec_features` (bae13ba).

Best upload file remains `submission_level5.csv` (Val-B 0.1937), not uploaded by the run machine.
