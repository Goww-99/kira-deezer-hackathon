# Run report — level_2_tune on real data (2026-11-28)

```
Commit: dc86741 (clean)   Machine: MacBook Pro M4 Pro, 24 GB   Preset: mac_m4pro
Command: caffeinate -i python -m deezer_apc tune --level 2 --config configs/mac_m4pro.yaml
Result: OK   Time: 51 min 30 s (~3.3 min per variant)   Peak RSS: 12.6 GB (EASE 30k fitted fine)
```

Scored on the fixed subsample: 4,000 validation playlists, 1,977 of them Val-B. No submission written; presets
not edited.

## ⚠️ Header says `configured weights`, not the last level-2 weights

The level-2 pools on this machine were written by **6dab1c7**, before `level2/meta.json` existed. The tuner
therefore did not recognise them as a level-2 run on this split and used the configured (untuned) weights.

Consequences:
- `current settings` scores **0.1598**. That is *below* level 1 on the same subsample (0.1639 in level_1_tune), because
  the untuned blend is weaker. The full level-2 run reached 0.1671 only with tuned weights (0.1587 fixed).
- All variants sit within **0.1591–0.1604**, except `item_knn_beta=0.7` (0.1580). At 1,977 playlists that is noise:
  the table does **not** support a change.

To get a meaningful level_2_tune, re-run level 2 with the current code first (it writes `meta.json` + weights),
then tune again. Level 3 needs `meta.json` too, so level 2 is being re-run here before level_3 anyway.

## Table (Val-B, best first)

```
  model                            overall    title_only       title_1        first5       first10      title_10  title_25rand
  candidates.item_knn_beta=1.0      0.1604        0.0963        0.1210        0.1777        0.1555        0.1647        0.2238
  candidates.title_k=10             0.1603        0.0963        0.1200        0.1766        0.1549        0.1649        0.2248
  candidates.cooc_a=0.8             0.1600        0.0963        0.1192        0.1758        0.1545        0.1647        0.2246
  candidates.ease_lambda=200.0      0.1598        0.0963        0.1193        0.1761        0.1545        0.1643        0.2243
  candidates.ease_top=30000         0.1598        0.0963        0.1189        0.1767        0.1550        0.1645        0.2224
  candidates.ease_lambda=1000.0     0.1598        0.0963        0.1210        0.1765        0.1545        0.1642        0.2227
  current settings                  0.1598        0.0963        0.1196        0.1766        0.1549        0.1641        0.2241
  candidates.title_min_sim=0.2      0.1598        0.0963        0.1196        0.1766        0.1549        0.1641        0.2241
  candidates.title_min_sim=0.5      0.1598        0.0963        0.1196        0.1766        0.1549        0.1641        0.2241
  candidates.n_cand=300             0.1597        0.0965        0.1194        0.1757        0.1549        0.1642        0.2233
  candidates.user_knn_beta=0.8      0.1596        0.0963        0.1303        0.1752        0.1543        0.1635        0.2168
  candidates.title_k=60             0.1595        0.0950        0.1194        0.1766        0.1549        0.1640        0.2235
  candidates.user_knn_beta=0.4      0.1591        0.0963        0.1137        0.1751        0.1547        0.1633        0.2276
  candidates.item_knn_beta=0.7      0.1580        0.0963        0.1186        0.1742        0.1536        0.1621        0.2204
```

## Reading (with the weights caveat above)

1. **No variant moves the overall score beyond noise** (±0.0006 around 0.1598). With untuned weights, generator
   settings matter less than the blend itself.
2. **`title_min_sim` 0.2 and 0.5 are identical to current**, in every scenario and to 4 decimals. The filter
   `col >= title_min_sim` in `titles.py:99` never binds: the `title_k` nearest of ~95k titles all seem to have
   similarity ≥ 0.5. To make it matter, try ≥ 0.7, or lower `title_k`.
3. **title_only** is unchanged (0.0963) everywhere except `title_k=60` (0.0950) and `n_cand=300` (0.0965). Fewer pooled
   titles (`title_k=10`) does not hurt.
4. **user_knn_beta trades scenarios:**
   - 0.8 helps title_1 (+0.011) but hurts title_25rand (−0.007);
   - 0.4 does the opposite (title_1 −0.006, title_25rand +0.004).
   - A per-scenario beta, or the level-3 ranker, could take both gains.
5. **`item_knn_beta=0.7`** is the only clear loser (−0.0018). Stronger popularity damping on item-kNN hurts.
6. **EASE 30k** fits fine on the Mac (peak 12.6 GB for the whole run) but adds nothing visible at this point.

## Combined with level_1_tune

`cooc_b=3.0` (+0.0045 at level 1) was not in the level-2 grid. It is the only clearly positive change found so far.
Suggestion: add `candidates.cooc_b: [3.0]` to `level2_params` and re-tune after a fresh level-2 run.

## Next on the run machine

1. Re-run level 2 with the current code: writes `meta.json` for level 3, plus tuned weights.
2. level_3 (`run --level 3`), then level_4.

Note: a new commit `16f584b Report Level 4 local validation run` appeared on the branch during this run.
