# Run report — audio study (2026-11-29, step 2 of 3)

```
Commit: fc96f7b (code = e2671f8, clean)   Machine: MacBook Pro M4 Pro, 24 GB   Preset: mac_m4pro
Command: caffeinate -i python -m deezer_apc audio-study --config configs/mac_m4pro.yaml
Result: OK   Time: 46 s (01:25:28 → 01:26:14)   Peak RSS: 8.7 GB   (reads audio only; nothing in the pipeline changed)
```

## Printed output (whole table)

```
Audio study on 99,198 tracks (sampled among the 300,000 most played), 1,000 queries.
Median cosine between random tracks (uncentred): 0.929  (1 = all identical)
Reference: kNN on the centred full vectors as shipped (organisers' int8).

                            variant  dim  variance kept  int8 levels  overlap@50  same artist@10
       organisers' int8 (reference) 1024            NaN       10.294       1.000           0.083
pipeline now: uncentred PCA -> int8  128            NaN        2.975       0.916           0.081
     uncentred PCA, float (no int8)  128            NaN          NaN       0.989           0.083
          centred PCA -> int8 (fix)  128          0.992       23.688       0.983           0.083
pipeline now: uncentred PCA -> int8  256            NaN        2.113       0.917           0.081
     uncentred PCA, float (no int8)  256            NaN          NaN       0.995           0.083
          centred PCA -> int8 (fix)  256          0.997       16.830       0.986           0.083
pipeline now: uncentred PCA -> int8  512            NaN        1.497       0.917           0.081
     uncentred PCA, float (no int8)  512            NaN          NaN       0.997           0.083
          centred PCA -> int8 (fix)  512          0.999       11.928       0.986           0.083

Reading: overlap@k close to 1 = the variant finds the same neighbours as the full vectors.
If 'centred PCA -> int8' beats 'pipeline now' at the same dim, the fix is worth a rebuild;
compare dims to choose data.audio_dim (memory: n_tracks x dim bytes as int8).
```

**Median cosine line:** `Median cosine between random tracks (uncentred): 0.929`.

## Reading

1. **The int8 re-quantisation of the uncentred projection is the loss, not the projection itself.**
   - The uncentred PCA in float keeps neighbours almost perfectly (overlap@50 0.989 at 128).
   - Re-quantised to int8 it falls to 0.916. Only **~3 distinct int8 levels** are used per dimension: the shared
     dominant direction (median cosine 0.929) takes up the whole int8 range.
   - The run machine introduced this projection (1024 → 128 uncentred + int8 re-quantisation) on 2026-11-28 to fit
     the 8.25M-track audio table into 24 GB. The centring step in the fix is what it was missing.
2. **Centred PCA → int8 (the fix) recovers most of it:** 0.983 at 128 (~24 levels), 0.986 at 256, 0.986 at 512.
   Variance kept is 0.992 / 0.997 / 0.999.
3. **Going above 128 dims adds almost nothing** with the fix (+0.003 overlap at 256, +0.003 at 512) and doubles or
   quadruples memory (8.25M × dim bytes).
4. `same artist@10` is ~0.08 for every variant. Audio neighbours rarely share the artist, as expected for a
   content signal.

## Rules for the FINAL RUN (RUNNING.md), applied

| Rule | Evaluation | Result |
|---|---|---|
| `data.audio_center=true` if the fix beats "pipeline now" by ≥ 0.03 overlap@50 at dim 128 | 0.983 − 0.916 = **+0.067** | **on** |
| `data.audio_dim=256` if centred 256 beats centred 128 by ≥ 0.03 overlap@50 | 0.986 − 0.983 = +0.003 | **off: keep 128** |

From step 1 (tune 5 recall): `ranking.zoo=[{lgbm_truncation_level: 200}, {catboost_loss: QuerySoftMax}]`;
`n_cand` stays 200.

Next: step 3, the FINAL RUN. The command and the reasons are written at the top of
`2026-11-29_final_mac_m4pro.md` before it starts.
