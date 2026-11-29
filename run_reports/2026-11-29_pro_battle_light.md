# Recall battle (5 light plugins) + pop_tail guess + final pick — MacBook Pro M4 Pro (2026-11-29)

Code: `48135e7`. No code changed, nothing uploaded.

## 1. Forced pop_tail guess (FINAL B export only)

```bash
caffeinate -i python scripts/recall_battle.py --config configs/mac_m4pro.yaml \
  --input outputs/exports/ranks_mac_m4pro_final_20261129-065949.parquet \
  --no-album --force 'pop_tail={"K": 20, "w": 5.0}'
```

```
base (FINAL B export only): Val-A 0.1999 (R 0.1776) | Val-B 0.1977 (R 0.1759 N 0.2256)
FORCED [('pop_tail', {'K': 20, 'w': 5.0})]: Val-B 0.1970 (R 0.1751 N 0.2251) | dB -0.0007 dRecallB -0.0008 (written regardless)
test: pop_tail applied (2s)
VERDICT: NEW BEST Val-B 0.1970 (-0.0007 vs base) -> outputs/submissions/submission_battle_20261129-110613.csv
submission: 350,000 rows | 7,000 evaluated playlists
Elapsed 42s
```

- Base check passed (0.1977). Copied to `outputs/submissions/submission_poptail_guess.csv` (check-submission OK).
- Note: the VERDICT says "NEW BEST" with a negative delta — looks like a label bug in `--force` mode.

## 2. Light plugins on the v3 base

```bash
caffeinate -i python scripts/recall_battle.py --config configs/mac_m4pro.yaml \
  --input outputs/exports/ranks_mac_m4pro_final_20261129-065949.parquet \
  --only pop_tail,title_exact,prf_album,artist_cap,late_position
```

Base check passed: Val-B 0.2004. No plugin beats it; STACK empty; VERDICT keep inject v3/v1. 426 s.

## 3. Final pick on this Mac

**`outputs/submissions/FINAL_UPLOAD_inject_v3_valB0.2004.csv`** = Air inject v3 (`submission_inject_20261129-095027.csv`,
byte-identical): Val-B 0.2004 | NDCG@50 0.2279 | Recall@50 0.1788; check-submission OK (350,000 rows, 7,000 playlists),
template header / LF / no quotes. All 10 battle plugins on top of it: none > +0.0001 Val-B.

## Full output (light battle)

```
=== START 11:08:24
base (FINAL B + album injection v3): Val-A 0.2056 (R 0.1834) | Val-B 0.2004 (R 0.1788 N 0.2279)
  artist_cap {'c': 3, 'd': 10, 'seed_aware': True}: Val-A 0.2044 (R 0.1820) 0s
  artist_cap {'c': 3, 'd': 10, 'seed_aware': False}: Val-A 0.2043 (R 0.1820) 0s
  artist_cap {'c': 3, 'd': 50, 'seed_aware': True}: Val-A 0.1971 (R 0.1750) 0s
  artist_cap {'c': 3, 'd': 50, 'seed_aware': False}: Val-A 0.1944 (R 0.1735) 0s
  artist_cap {'c': 5, 'd': 10, 'seed_aware': True}: Val-A 0.2047 (R 0.1823) 0s
  artist_cap {'c': 5, 'd': 10, 'seed_aware': False}: Val-A 0.2044 (R 0.1820) 0s
  artist_cap {'c': 5, 'd': 50, 'seed_aware': True}: Val-A 0.1990 (R 0.1766) 0s
  artist_cap {'c': 5, 'd': 50, 'seed_aware': False}: Val-A 0.1965 (R 0.1748) 0s
  artist_cap {'c': 8, 'd': 10, 'seed_aware': True}: Val-A 0.2049 (R 0.1825) 0s
  artist_cap {'c': 8, 'd': 10, 'seed_aware': False}: Val-A 0.2049 (R 0.1826) 0s
  artist_cap {'c': 8, 'd': 50, 'seed_aware': True}: Val-A 0.2010 (R 0.1786) 0s
  artist_cap {'c': 8, 'd': 50, 'seed_aware': False}: Val-A 0.1986 (R 0.1766) 0s
  late_position {'w': 0.5, 'k0': 20, 'a': 20.0}: Val-A 0.2057 (R 0.1834) 2s
  late_position {'w': 1.0, 'k0': 0, 'a': 20.0}: Val-A 0.2051 (R 0.1833) 1s
  late_position {'w': 1.0, 'k0': 20, 'a': 20.0}: Val-A 0.2055 (R 0.1833) 1s
  late_position {'w': 3.0, 'k0': 0, 'a': 20.0}: Val-A 0.2034 (R 0.1827) 1s
  late_position {'w': 3.0, 'k0': 20, 'a': 20.0}: Val-A 0.2052 (R 0.1827) 1s
  late_position {'w': 8.0, 'k0': 0, 'a': 20.0}: Val-A 0.2009 (R 0.1823) 1s
  late_position {'w': 8.0, 'k0': 20, 'a': 20.0}: Val-A 0.2045 (R 0.1822) 1s
  late_position {'w': 3.0, 'k0': 10, 'a': 5.0}: Val-A 0.2051 (R 0.1827) 1s
  late_position {'w': 3.0, 'k0': 10, 'a': 100.0}: Val-A 0.2051 (R 0.1827) 1s
  pop_tail {'K': 20, 'w': 2.0}: Val-A 0.2053 (R 0.1831) 1s
  pop_tail {'K': 20, 'w': 5.0}: Val-A 0.2049 (R 0.1826) 1s
  pop_tail {'K': 20, 'w': 10.0}: Val-A 0.2032 (R 0.1807) 1s
  pop_tail {'K': 30, 'w': 2.0}: Val-A 0.2053 (R 0.1831) 1s
  pop_tail {'K': 30, 'w': 5.0}: Val-A 0.2049 (R 0.1826) 1s
  pop_tail {'K': 30, 'w': 10.0}: Val-A 0.2033 (R 0.1807) 1s
  pop_tail {'K': 40, 'w': 2.0}: Val-A 0.2054 (R 0.1831) 1s
  pop_tail {'K': 40, 'w': 5.0}: Val-A 0.2050 (R 0.1827) 1s
  pop_tail {'K': 40, 'w': 10.0}: Val-A 0.2041 (R 0.1817) 1s
  pop_tail {'K': 45, 'w': 1.0}: Val-A 0.2054 (R 0.1831) 1s
  prf_album {'K': 10, 'm': 3, 'N': 3, 'P': 40}: Val-A 0.2049 (R 0.1825) 5s
  prf_album {'K': 10, 'm': 2, 'N': 5, 'P': 20}: Val-A 0.2018 (R 0.1795) 1s
  prf_album {'K': 10, 'm': 2, 'N': 10, 'P': 40}: Val-A 0.1995 (R 0.1769) 1s
  prf_album {'K': 10, 'm': 3, 'N': 5, 'P': 20}: Val-A 0.2042 (R 0.1818) 1s
  prf_album {'K': 10, 'm': 3, 'N': 10, 'P': 40}: Val-A 0.2041 (R 0.1817) 1s
  prf_album {'K': 20, 'm': 2, 'N': 5, 'P': 20}: Val-A 0.2003 (R 0.1781) 1s
  prf_album {'K': 20, 'm': 2, 'N': 10, 'P': 40}: Val-A 0.1971 (R 0.1743) 1s
  prf_album {'K': 20, 'm': 3, 'N': 5, 'P': 20}: Val-A 0.2033 (R 0.1809) 1s
  prf_album {'K': 20, 'm': 3, 'N': 10, 'P': 40}: Val-A 0.2024 (R 0.1798) 1s
  prf_album {'K': 20, 'm': 4, 'N': 10, 'P': 30}: Val-A 0.2041 (R 0.1816) 1s
  prf_album {'K': 10, 'm': 2, 'N': 5, 'P': 45}: Val-A 0.2026 (R 0.1801) 1s
  title_exact {'scen': ('title_only',), 'n': 5, 'p': 30, 'w': 0.0}: Val-A 0.2055 (R 0.1832) 1s
  title_exact {'scen': ('title_only',), 'n': 5, 'p': 10, 'w': 0.0}: Val-A 0.2054 (R 0.1832) 0s
  title_exact {'scen': ('title_only',), 'n': 15, 'p': 10, 'w': 0.0}: Val-A 0.2052 (R 0.1830) 0s
  title_exact {'scen': ('title_only',), 'n': 15, 'p': 30, 'w': 0.0}: Val-A 0.2053 (R 0.1830) 0s
  title_exact {'scen': ('title_only', 'title_1'), 'n': 15, 'p': 30, 'w': 0.0}: Val-A 0.2037 (R 0.1814) 1s
  title_exact {'scen': ('title_only', 'title_1', 'title_10', 'title_25rand'), 'n': 5, 'p': 10, 'w': 0.0}: Val-A 0.1993 (R 0.1781) 1s
  title_exact {'scen': ('title_only', 'title_1', 'title_10', 'title_25rand'), 'n': 5, 'p': 30, 'w': 0.0}: Val-A 0.2004 (R 0.1781) 1s
  title_exact {'scen': ('title_only', 'title_1', 'title_10', 'title_25rand'), 'n': 15, 'p': 10, 'w': 0.0}: Val-A 0.1868 (R 0.1661) 1s
  title_exact {'scen': ('title_only', 'title_1', 'title_10', 'title_25rand'), 'n': 15, 'p': 30, 'w': 0.0}: Val-A 0.1897 (R 0.1669) 1s
  title_exact {'scen': ('title_only', 'title_1', 'title_10', 'title_25rand'), 'n': 0, 'p': 30, 'w': 5.0}: Val-A 0.2056 (R 0.1833) 0s
  title_exact {'scen': ('title_only', 'title_1', 'title_10', 'title_25rand'), 'n': 0, 'p': 30, 'w': 20.0}: Val-A 0.2054 (R 0.1833) 0s
  title_exact {'scen': ('title_only', 'title_1'), 'n': 10, 'p': 20, 'w': 10.0}: Val-A 0.2042 (R 0.1820) 0s

LEADERBOARD (sorted by Val-B score; deltas vs base)
  plugin                   Val-A       dA   Val-B       dB  dRecallB  params
  title_exact             0.2056  +0.0000  0.2004  +0.0000   -0.0000  {'scen': ('title_only', 'title_1', 'title_10', 'title_25rand'), 'n': 0, 'p': 30, 'w': 5.0}
  late_position           0.2057  +0.0001  0.2004  -0.0000   -0.0000  {'w': 0.5, 'k0': 20, 'a': 20.0}
  prf_album               0.2049  -0.0007  0.2002  -0.0002   -0.0001  {'K': 10, 'm': 3, 'N': 3, 'P': 40}
  pop_tail                0.2054  -0.0002  0.2002  -0.0002   -0.0003  {'K': 45, 'w': 1.0}
  artist_cap              0.2049  -0.0007  0.2000  -0.0004   -0.0004  {'c': 8, 'd': 10, 'seed_aware': False}

STACK empty: Val-A 0.2056 | Val-B 0.2004 (R 0.1788 N 0.2279) | dB +0.0000 dRecallB +0.0000
VERDICT: NOT better than the base by 0.0005 on Val-B -> keep submission_inject v3/v1
Elapsed 426s
=== END exit 0 11:15:31
```
