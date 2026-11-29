# Recall battle (5 heavier plugins) — MacBook Pro M4 Pro (2026-11-29)

Code: `160ea9a`. `pytest -q tests/test_recall_battle.py tests/test_plugin_*.py`: **39 passed**. Nothing else was
running. No code changed, nothing uploaded.

## Command

```bash
caffeinate -i python scripts/recall_battle.py --config configs/mac_m4pro.yaml \
  --input outputs/exports/ranks_mac_m4pro_final_20261129-065949.parquet \
  --only cooc_expand,neighbor_complete,emb_centroid,transition_next,seed_artist_top
```

## Summary

- **Base check passed:** `base (FINAL B + album injection v3): Val-A 0.2056 (R 0.1834) | Val-B 0.2004 (R 0.1788 N 0.2279)`.

| plugin | Val-A | dA | Val-B | dB | dRecallB | best params |
|---|---|---|---|---|---|---|
| transition_next | 0.2057 | +0.0001 | 0.2004 | +0.0000 | -0.0000 | W 10, N 0, P 30, L 1, w 3.0 |
| seed_artist_top | 0.2055 | -0.0001 | 0.2003 | -0.0001 | +0.0000 | boost, a 2, w 3.0 |
| neighbor_complete | 0.2038 | -0.0018 | 0.1990 | -0.0014 | -0.0014 | T 0.7, N 3, P 40, p 4 |
| emb_centroid | 0.2026 | -0.0030 | 0.1979 | -0.0025 | -0.0026 | n 2, pos 48, seeds |
| cooc_expand | 0.2013 | -0.0043 | 0.1969 | -0.0034 | -0.0035 | beta 0.3, n 3, pos 45 |

- **STACK empty** (no plugin qualified). **VERDICT: NOT better than the base by 0.0005 on Val-B -> keep submission_inject v3/v1.**
- Reading: every plugin that *inserts new candidates* (cooc_expand, emb_centroid, neighbor_complete) loses, more the
  more it inserts (N 8–12: Val-A 0.187–0.199). The ranker already saw and rejected these tracks; inserting them
  pushes correct ones out of the top 50. The two re-weighting plugins (transition_next with N 0, seed_artist_top
  boost) are neutral.
- Time 690 s (11.5 min), peak RSS 4.8 GB.

## Full output

```
=== START 10:18:48
base (FINAL B + album injection v3): Val-A 0.2056 (R 0.1834) | Val-B 0.2004 (R 0.1788 N 0.2279)
  cooc_expand {'beta': 0.3, 'n': 3, 'pos': 45}: Val-A 0.2013 (R 0.1788) 32s
  cooc_expand {'beta': 0.3, 'n': 3, 'pos': 30}: Val-A 0.2004 (R 0.1780) 0s
  cooc_expand {'beta': 0.3, 'n': 8, 'pos': 45}: Val-A 0.1990 (R 0.1764) 0s
  cooc_expand {'beta': 0.3, 'n': 8, 'pos': 30}: Val-A 0.1925 (R 0.1698) 0s
  cooc_expand {'beta': 0.6, 'n': 3, 'pos': 45}: Val-A 0.2009 (R 0.1783) 32s
  cooc_expand {'beta': 0.6, 'n': 3, 'pos': 30}: Val-A 0.2000 (R 0.1775) 0s
  cooc_expand {'beta': 0.6, 'n': 8, 'pos': 45}: Val-A 0.1984 (R 0.1757) 0s
  cooc_expand {'beta': 0.6, 'n': 8, 'pos': 30}: Val-A 0.1916 (R 0.1689) 0s
  cooc_expand {'beta': 0.45, 'n': 5, 'pos': 40}: Val-A 0.1983 (R 0.1757) 32s
  cooc_expand {'beta': 0.45, 'n': 12, 'pos': 38}: Val-A 0.1871 (R 0.1639) 1s
  emb_centroid {'n': 2, 'pos': 48, 'source': 'seeds'}: Val-A 0.2026 (R 0.1801) 4s
  emb_centroid {'n': 3, 'pos': 25, 'source': 'seeds'}: Val-A 0.1998 (R 0.1775) 0s
  emb_centroid {'n': 3, 'pos': 45, 'source': 'seeds'}: Val-A 0.2008 (R 0.1783) 0s
  emb_centroid {'n': 8, 'pos': 25, 'source': 'seeds'}: Val-A 0.1909 (R 0.1685) 0s
  emb_centroid {'n': 8, 'pos': 45, 'source': 'seeds'}: Val-A 0.1983 (R 0.1756) 0s
  emb_centroid {'n': 3, 'pos': 45, 'source': 'top10'}: Val-A 0.2007 (R 0.1781) 4s
  emb_centroid {'n': 8, 'pos': 45, 'source': 'top10'}: Val-A 0.1982 (R 0.1757) 0s
  emb_centroid {'n': 3, 'pos': 25, 'source': 'mix'}: Val-A 0.1996 (R 0.1773) 4s
  emb_centroid {'n': 3, 'pos': 45, 'source': 'mix'}: Val-A 0.2007 (R 0.1781) 0s
  emb_centroid {'n': 8, 'pos': 45, 'source': 'mix'}: Val-A 0.1981 (R 0.1754) 0s
  neighbor_complete {'T': 0.7, 'N': 3, 'P': 40, 'p': 4}: Val-A 0.2038 (R 0.1814) 1s
  neighbor_complete {'T': 0.7, 'N': 3, 'P': 20, 'p': 4}: Val-A 0.2034 (R 0.1812) 0s
  neighbor_complete {'T': 0.7, 'N': 10, 'P': 40, 'p': 4}: Val-A 0.1999 (R 0.1772) 0s
  neighbor_complete {'T': 0.7, 'N': 10, 'P': 20, 'p': 4}: Val-A 0.1988 (R 0.1766) 0s
  neighbor_complete {'T': 0.5, 'N': 3, 'P': 40, 'p': 4}: Val-A 0.2028 (R 0.1803) 2s
  neighbor_complete {'T': 0.5, 'N': 3, 'P': 20, 'p': 4}: Val-A 0.2021 (R 0.1798) 0s
  neighbor_complete {'T': 0.5, 'N': 10, 'P': 40, 'p': 4}: Val-A 0.1964 (R 0.1734) 0s
  neighbor_complete {'T': 0.5, 'N': 10, 'P': 20, 'p': 4}: Val-A 0.1945 (R 0.1720) 0s
  seed_artist_top {'mode': 'inject', 'a': 2, 'N': 3, 'P': 35, 'scen': ('title_1', 'first5')}: Val-A 0.2051 (R 0.1829) 1s
  seed_artist_top {'mode': 'inject', 'a': 2, 'N': 3, 'P': 15, 'scen': ('title_1', 'first5')}: Val-A 0.2052 (R 0.1830) 0s
  seed_artist_top {'mode': 'inject', 'a': 2, 'N': 8, 'P': 35, 'scen': ('title_1', 'first5')}: Val-A 0.2043 (R 0.1820) 0s
  seed_artist_top {'mode': 'inject', 'a': 1, 'N': 3, 'P': 35, 'scen': ('title_1', 'first5')}: Val-A 0.2052 (R 0.1829) 2s
  seed_artist_top {'mode': 'inject', 'a': 1, 'N': 8, 'P': 35, 'scen': ('title_1', 'first5')}: Val-A 0.2045 (R 0.1821) 1s
  seed_artist_top {'mode': 'inject', 'a': 1, 'N': 3, 'P': 15, 'scen': ('title_1', 'first5')}: Val-A 0.2052 (R 0.1830) 0s
  seed_artist_top {'mode': 'inject', 'a': 2, 'N': 3, 'P': 35, 'scen': ('title_1', 'first5', 'first10', 'title_10', 'title_25rand', 'other')}: Val-A 0.2036 (R 0.1814) 7s
  seed_artist_top {'mode': 'inject', 'a': 2, 'N': 8, 'P': 35, 'scen': ('title_1', 'first5', 'first10', 'title_10', 'title_25rand', 'other')}: Val-A 0.1997 (R 0.1774) 1s
  seed_artist_top {'mode': 'inject', 'a': 1, 'N': 3, 'P': 35, 'scen': ('title_1', 'first5', 'first10', 'title_10', 'title_25rand', 'other')}: Val-A 0.2036 (R 0.1814) 9s
  seed_artist_top {'mode': 'inject', 'a': 1, 'N': 8, 'P': 15, 'scen': ('title_1', 'first5', 'first10', 'title_10', 'title_25rand', 'other')}: Val-A 0.2001 (R 0.1784) 1s
  seed_artist_top {'mode': 'boost', 'a': 2, 'w': 3.0, 'scen': ('title_1', 'first5', 'first10', 'title_10', 'title_25rand', 'other')}: Val-A 0.2055 (R 0.1834) 0s
  seed_artist_top {'mode': 'boost', 'a': 1, 'w': 6.0, 'scen': ('title_1', 'first5')}: Val-A 0.2055 (R 0.1834) 1s
  transition_next {'W': 3, 'N': 3, 'P': 30, 'L': 1, 'w': 0.0}: Val-A 0.2017 (R 0.1793) 3s
  transition_next {'W': 3, 'N': 3, 'P': 10, 'L': 1, 'w': 0.0}: Val-A 0.2009 (R 0.1793) 1s
  transition_next {'W': 10, 'N': 3, 'P': 10, 'L': 1, 'w': 0.0}: Val-A 0.2010 (R 0.1794) 1s
  transition_next {'W': 3, 'N': 8, 'P': 30, 'L': 1, 'w': 0.0}: Val-A 0.1962 (R 0.1736) 1s
  transition_next {'W': 10, 'N': 8, 'P': 30, 'L': 1, 'w': 0.0}: Val-A 0.1963 (R 0.1737) 1s
  transition_next {'W': 10, 'N': 8, 'P': 10, 'L': 1, 'w': 0.0}: Val-A 0.1947 (R 0.1736) 1s
  transition_next {'W': 10, 'N': 8, 'P': 30, 'L': 3, 'w': 0.0}: Val-A 0.1959 (R 0.1733) 3s
  transition_next {'W': 10, 'N': 0, 'P': 30, 'L': 1, 'w': 3.0}: Val-A 0.2057 (R 0.1833) 1s
  transition_next {'W': 3, 'N': 0, 'P': 30, 'L': 3, 'w': 10.0}: Val-A 0.2053 (R 0.1833) 1s
  transition_next {'W': 3, 'N': 3, 'P': 10, 'L': 1, 'w': 3.0}: Val-A 0.2010 (R 0.1793) 1s

LEADERBOARD (sorted by Val-B score; deltas vs base)
  plugin                   Val-A       dA   Val-B       dB  dRecallB  params
  transition_next         0.2057  +0.0001  0.2004  +0.0000   -0.0000  {'W': 10, 'N': 0, 'P': 30, 'L': 1, 'w': 3.0}
  seed_artist_top         0.2055  -0.0001  0.2003  -0.0001   +0.0000  {'mode': 'boost', 'a': 2, 'w': 3.0, 'scen': ('title_1', 'first5', 'first10', 'title_10', 'title_25rand', 'other')}
  neighbor_complete       0.2038  -0.0018  0.1990  -0.0014   -0.0014  {'T': 0.7, 'N': 3, 'P': 40, 'p': 4}
  emb_centroid            0.2026  -0.0030  0.1979  -0.0025   -0.0026  {'n': 2, 'pos': 48, 'source': 'seeds'}
  cooc_expand             0.2013  -0.0043  0.1969  -0.0034   -0.0035  {'beta': 0.3, 'n': 3, 'pos': 45}

STACK empty: Val-A 0.2056 | Val-B 0.2004 (R 0.1788 N 0.2279) | dB +0.0000 dRecallB +0.0000
VERDICT: NOT better than the base by 0.0005 on Val-B -> keep submission_inject v3/v1
Elapsed 690s
      690.54 real       444.15 user       244.73 sys
          4838817792  maximum resident set size
                   0  average shared memory size
                   0  average unshared data size
                   0  average unshared stack size
             4363363  page reclaims
                 363  page faults
                   0  swaps
                   0  block input operations
                   0  block output operations
                   0  messages sent
                   0  messages received
                   0  signals received
                  55  voluntary context switches
              197004  involuntary context switches
       4503351715555  instructions retired
       2857644693787  cycles elapsed
          8221023624  peak memory footprint
=== END exit 0 10:30:19
```
