# Run report — tune 3 (level-3 ranker settings) on real data (2026-11-28)

```
Commit: dec687e (code = 18f3087, clean)   Machine: MacBook Pro M4 Pro, 24 GB   Preset: mac_m4pro
Command: caffeinate -i python -m deezer_apc tune --level 3 --config configs/mac_m4pro.yaml
Result: OK   Time: 11 min 55 s   Peak RSS: 9.7 GB
```

Input: the level-2 pools from the 18:07 re-run (cooc_b = 2.0, split `1af2c75a20`). Scored on the **full** Val-B
(4,999 playlists), so the rows are comparable with the level_3 run (0.1819). No submission written; presets not edited.

## Table (Val-B, best first; each row = best of blend / LightGBM / CatBoost / average)

```
  model                                 overall    title_only       title_1        first5       first10      title_10  title_25rand
  ranking.lgbm_objective=rank_xendcg     0.1826        0.0981        0.1637        0.1811        0.1815        0.1847        0.2792
  ranking.lgbm_bag=3                     0.1821        0.0977        0.1615        0.1808        0.1815        0.1842        0.2795
  ranking.per_scenario=true              0.1820        0.0980        0.1618        0.1810        0.1807        0.1842        0.2792
  current settings                       0.1819        0.0960        0.1618        0.1810        0.1805        0.1842        0.2797
  ranking.lgbm_num_leaves=127            0.1818        0.0977        0.1615        0.1806        0.1807        0.1839        0.2792
  ranking.lgbm_num_leaves=255            0.1818        0.0977        0.1615        0.1806        0.1807        0.1839        0.2792
  ranking.lgbm_learning_rate=0.03        0.1818        0.0977        0.1615        0.1806        0.1807        0.1839        0.2792
  ranking.lgbm_min_child_samples=20      0.1818        0.0977        0.1615        0.1806        0.1807        0.1839        0.2792
  ranking.lgbm_min_child_samples=100     0.1818        0.0977        0.1615        0.1806        0.1807        0.1839        0.2792
  ranking.max_neg=200                    0.1814        0.0981        0.1616        0.1798        0.1812        0.1827        0.2805
  ranking.max_neg=300                    0.1813        0.0982        0.1619        0.1784        0.1808        0.1829        0.2808
```

**Model behind each row:**

| Model | Rows |
|---|---|
| LightGBM + CatBoost | rank_xendcg, bag=3, current settings |
| per-scenario choice | per_scenario=true |
| **CatBoost alone** | num_leaves 127 / 255, learning_rate 0.03, min_child 20 / 100, max_neg 200 / 300 |

## Reading

1. **Best: `lgbm_objective=rank_xendcg`**, 0.1826 (+0.0007). The gain is on title_1 (+0.0019), title_only (+0.0021),
   first10 and title_10 (+0.0005). This is the only variant where the LightGBM side clearly improves the average.
2. **Five LightGBM variants are identical rows (0.1818 = CatBoost alone):** more leaves, lower learning rate, and
   min_child 20 / 100. With these settings LightGBM got worse, so the average lost to CatBoost, and the
   comparison picked CatBoost alone. The table hides how much worse LightGBM itself was. Logging the LightGBM-only score
   per variant would help.
3. **More negatives hurt:** `max_neg` 200 / 300 give 0.1814 / 0.1813, and first5 drops the most (−0.0026). Keep 100.
4. **`per_scenario=true` fixes title_only** (0.0960 → 0.0980, i.e. back to the blend level), but gives back a little on
   title_25rand. The net is +0.0001.
5. **`lgbm_bag=3`:** +0.0002.
6. **All gains are ≤ +0.0007, about the noise level** of a 5k-playlist Val-B. Ranker hyper-parameters look
   saturated on these features and pools. The bigger levers are upstream:
   - level 5 (more ranker training playlists + pair features);
   - pools with cooc_b = 3.0 (level_1_tune +0.0045);
   - SASRec trained longer (level_4 loss still falling).

## Suggested follow-ups (team decides)

- Try the combination `rank_xendcg + per_scenario + lgbm_bag=3` in one run (`run --level 3`, ~3 min). The gains touch
  different scenarios and may add up to ~+0.001.
- Keep `max_neg=100`.

## Next on the run machine

Pulling `8fd5239` (tune 4 / tune 5 update) and `acc9002` (level 5 per-scenario on Val-A halves). Waiting for the
team's go on what to run next.
