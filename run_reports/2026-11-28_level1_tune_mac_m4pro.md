# Run report — level_1_tune on real data (2026-11-28)

```
Commit: dc86741 (clean)   Machine: MacBook Pro M4 Pro, 24 GB   Preset: mac_m4pro
Command: caffeinate -i python -m deezer_apc tune --level 1 --config configs/mac_m4pro.yaml
Result: OK   Time: 9 min 13 s (~50 s per variant)   Peak RSS: 4.2 GB
```

Scored on the fixed subsample: 4,000 validation playlists, 1,977 of them Val-B. Weights are the configured level-1
weights. No submission written; presets not edited.

## Table (Val-B, best first)

```
  model                     overall    title_only       title_1        first5       first10      title_10  title_25rand
  candidates.cooc_b=3.0      0.1684        0.0942        0.1364        0.1868        0.1688        0.1713        0.2352
  candidates.cooc_a=0.8      0.1646        0.0942        0.1330        0.1818        0.1584        0.1694        0.2258
  candidates.n_cand=500      0.1640        0.0945        0.1365        0.1812        0.1584        0.1681        0.2237
  current settings           0.1639        0.0942        0.1364        0.1813        0.1582        0.1682        0.2235
  candidates.n_cand=300      0.1639        0.0942        0.1364        0.1812        0.1582        0.1681        0.2234
  candidates.n_cand=100      0.1637        0.0937        0.1354        0.1812        0.1577        0.1683        0.2232
  candidates.cooc_a=0.3      0.1632        0.0942        0.1366        0.1799        0.1589        0.1675        0.2200
  candidates.cooc_c=0.5      0.1616        0.0942        0.1230        0.1763        0.1581        0.1652        0.2324
  candidates.cooc_c=0.15     0.1580        0.0942        0.1366        0.1749        0.1546        0.1621        0.2053
  candidates.cooc_c=0.0      0.1519        0.0942        0.1344        0.1719        0.1479        0.1549        0.1922
  candidates.cooc_b=1.0      0.1508        0.0942        0.1364        0.1724        0.1421        0.1547        0.1869
```

## Reading

1. **`cooc_b=3.0` is the clear winner** (+0.0045 overall, about +2.7%). It improves every seeded scenario:
   - first10 +0.0106, first5 +0.0055, title_10 +0.0031, title_25rand +0.0117;
   - title_1 is unchanged; title_only cannot change (no seeds).

   The trend is monotonic (b = 1 → 2 → 3: 0.1508 → 0.1639 → 0.1684), so b = 4–5 is worth one more try.
   Rewarding playlists that share many seeds helps.
2. **`cooc_a=0.8` is second** (+0.0007). This matches my earlier sweep on the full Val-A/Val-B (0.1635 / 0.1618 against
   0.1615 / 0.1606). Worth combining with b = 3.
3. **`n_cand` does not matter for a fixed blend** (100 / 300 / 500 within ±0.0003). The extra candidates fall below rank
   50. They only pay off with the level 3 ranker.
4. **`cooc_c` (popularity damping) should stay at 0.3.** Both lower and higher values hurt. c = 0.5 costs title_1
   −0.013, while title_25rand gains +0.009.
5. **Caveats:**
   - Variants are picked and reported on the same 1,977 Val-B playlists, so the winner's gain is slightly optimistic.
   - Differences below ~0.002 are within noise at this sample size.
   - The `cooc_b=3` gain is large enough to keep, but confirm it with a full level-1 or level-2 run.

## Suggested follow-ups (team decides)

- Try `candidates.cooc_b` in {3, 4, 5} and the combination `cooc_b=3 + cooc_a=0.8`.
- If kept, cooc is also a level-2 generator, so the gain should carry into level 2. Re-run level 2 with it.

## Environment fix on the run machine (please add to RUNNING.md §2)

With the `seq` + `rank` extras, **LightGBM segfaulted whenever torch was imported first** (it showed up in pytest).
- Cause: `lib_lightgbm.dylib` loads `@rpath/libomp.dylib` from `/opt/homebrew/opt/libomp/lib`, which was not
  installed. dyld then reused torch's bundled `torch/lib/libomp.dylib`, and that crashed.
- `brew install libomp` alone did not help: two different OpenMP runtimes were then loaded.
- Fix that works:

```bash
brew install libomp
TL=.venv/lib/python3.13/site-packages/torch/lib/libomp.dylib
cp -p $TL $TL.torch-original
ln -sf /opt/homebrew/opt/libomp/lib/libomp.dylib $TL
```

After the fix, torch (CPU + MPS) then LightGBM works in both orders, CatBoost is unaffected, and 277/277 tests pass.
Reinstalling torch undoes it. Without the fix, levels 3–4 would crash on this Mac whenever torch is imported before
LightGBM.

## Next on the run machine

level_2_tune is running now (`tune --level 2`). Then level_3 and level_4.
