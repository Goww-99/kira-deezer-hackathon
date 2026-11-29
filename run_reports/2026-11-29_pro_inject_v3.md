# Inject v3 (album of the last seeds) — MacBook Pro M4 Pro (2026-11-29)

Code: `a94fdf1`. `pytest -q tests/test_inject_mates.py`: **4 passed**. No scripts written, no code / config / split
changed, nothing uploaded.

## Command

```bash
caffeinate -i python scripts/inject_mates.py --config configs/mac_m4pro.yaml \
  --input outputs/exports/ranks_mac_m4pro_final_20261129-065949.parquet \
  --sources album,album_last1,album_last5 --fixed album=3,12,5 --beat 0.1997
```

## Summary

| Check / step | Result |
|---|---|
| Input export (FINAL B) | Val-B 0.1977 on its machine, 0.1977 here |
| **Sanity: v1 rebuilt** `album (3, 12, 5)` | **Val-B 0.1997** (Val-A 0.1999 -> 0.2035) — matches v1 |
| `album_last1` on top of v1 | Val-A rule (0, 0, 0) (no gain); per-scenario Val-B 0.1994 -> **not used** |
| `album_last5` on top of v1 | Val-A (2, 12, 20) 0.2042 (+0.0007), but Val-B 0.1995 (-0.0002) -> **not used** |
| Final (v1 only) | **Val-B 0.1997 \| NDCG@50 0.2271 \| Recall@50 0.1781**; vs current best 0.1997: -0.0000 |
| Test | 4,197 tracks injected / promoted |
| Submission written | `outputs/submissions/submission_inject_20261129-095047.csv` (350,000 rows, 7,000 playlists; identical rule to v1, not uploaded) |
| Time / memory | 741 s (12 min 21 s), peak RSS 5.6 GB |

Note: in the diagnostic table the `album_last1` / `album_last5` columns are identical to `album` (e.g. first10 3.04% /
1.27% / 0.95% for all three), while the candidate counts differ (226,013 / 28,836 / 124,926), so the restriction is
applied to the injection but apparently not to the diagnostic. The `title_25rand` / `title_only` rows are printed twice.

## Full output

```
=== START 09:38:49
input mac_m4pro_final: Val-B 0.1977 on its machine, 0.1977 here
share of ALL hidden tracks that are album / artist mates of a seed, by export position:
  scenario        hidden       album top50      album 51-300     album missing album_last1 top50album_last1 51-300album_last1 missing album_last5 top50album_last5 51-300album_last5 missing
  first10         48,487             3.04%             1.27%             0.95%             3.04%             1.27%             0.95%             3.04%             1.27%             0.95%
  first5          45,605             2.43%             0.55%             0.74%             2.43%             0.55%             0.74%             2.43%             0.55%             0.74%
  title_1         45,263             1.43%             0.30%             0.46%             1.43%             0.30%             0.46%             1.43%             0.30%             0.46%
  title_10       225,750             2.26%             0.87%             1.12%             2.26%             0.87%             1.12%             2.26%             0.87%             1.12%
  title_25rand    43,629             8.65%             3.49%             6.19%             8.65%             3.49%             6.19%             8.65%             3.49%             6.19%
  title_only      49,726             0.00%             0.00%             0.00%             0.00%             0.00%             0.00%             0.00%             0.00%             0.00%

album protect<300: 226,013 candidate mates; Val-A base 0.1999 -> global (3, 12, 5) (m, N, P) 0.2035; per scenario {'title_only': (3, 12, 5), 'title_1': (3, 12, 5), 'first5': (3, 12, 5), 'first10': (3, 12, 5), 'title_10': (3, 12, 5), 'title_25rand': (3, 12, 5)} (0s)
  top-5 global rules on Val-A: (3, 12, 5) 0.2035, (0, 0, 0) 0.1999
album: chosen on Val-A protect<300, rule (3, 12, 5)
Val-B after album:
  model           overall    title_only       title_1        first5       first10      title_10  title_25rand
  before           0.1977        0.0996        0.1689        0.1971        0.1992        0.2012        0.3073
  global           0.1997        0.0996        0.1689        0.1979        0.1992        0.2031        0.3168
  per scenario     0.1997        0.0996        0.1689        0.1979        0.1992        0.2031        0.3168

album_last1 protect<300: 28,836 candidate mates; Val-A base 0.2035 -> global (0, 0, 0) (m, N, P) 0.2035; per scenario {'title_only': (0, 0, 0), 'title_1': (0, 0, 0), 'first5': (1, 5, 20), 'first10': (0, 0, 0), 'title_10': (0, 0, 0), 'title_25rand': (0, 0, 0)} (7s)
  top-5 global rules on Val-A: (0, 0, 0) 0.2035, (2, 3, 0) 0.2035, (2, 3, 2) 0.2035, (2, 3, 5) 0.2035, (2, 3, 10) 0.2035
album_last1: chosen on Val-A protect<300, rule (0, 0, 0)
Val-B after album_last1:
  model           overall    title_only       title_1        first5       first10      title_10  title_25rand
  before           0.1997        0.0996        0.1689        0.1979        0.1992        0.2031        0.3168
  global           0.1997        0.0996        0.1689        0.1979        0.1992        0.2031        0.3168
  per scenario     0.1994        0.0996        0.1689        0.1955        0.1992        0.2031        0.3168
  album_last1: no Val-B gain -> not used

album_last5 protect<300: 124,926 candidate mates; Val-A base 0.2035 -> global (2, 12, 20) (m, N, P) 0.2042; per scenario {'title_only': (2, 12, 20), 'title_1': (2, 12, 20), 'first5': (2, 12, 20), 'first10': (2, 12, 20), 'title_10': (2, 12, 20), 'title_25rand': (2, 12, 20)} (8s)
  top-5 global rules on Val-A: (2, 12, 20) 0.2042, (2, 12, 10) 0.2041, (2, 8, 20) 0.2041, (2, 8, 10) 0.2041, (2, 5, 10) 0.2041
album_last5: chosen on Val-A protect<300, rule (2, 12, 20)
Val-B after album_last5:
  model           overall    title_only       title_1        first5       first10      title_10  title_25rand
  before           0.1997        0.0996        0.1689        0.1979        0.1992        0.2031        0.3168
  global           0.1995        0.0996        0.1689        0.1976        0.1994        0.2028        0.3168
  per scenario     0.1995        0.0996        0.1689        0.1976        0.1994        0.2028        0.3168
  album_last5: no Val-B gain -> not used

Injection on Val-B: SCORE 0.1997 | NDCG@50 0.2271 | Recall@50 0.1781 (4,999 playlists)
  scenario         score    ndcg  recall  playlists
  title_only      0.0996  0.1186  0.0859        501
  title_1         0.1689  0.2048  0.1437        487
  first5          0.1979  0.2290  0.1742        507
  first10         0.1992  0.2240  0.1793        516
  title_10        0.2031  0.2279  0.1832      2,500
  title_25rand    0.3168  0.3578  0.2843        488
rules used: {'album': ((3, 12, 5), None, 300)}
vs current best 0.1997: -0.0000
test: album injected / promoted 4,197 tracks

VERDICT: NEW BEST 0.1997 (+0.0020 vs export) -> submit /Users/gowthamvinayagamurthy/Desktop/Deezer Hackathon/outputs/submissions/submission_inject_20261129-095047.csv
submission: 350,000 rows | 7,000 evaluated playlists
Elapsed 741s
      741.30 real       363.28 user       374.32 sys
          5625643008  maximum resident set size
                   0  average shared memory size
                   0  average unshared data size
                   0  average unshared stack size
             2096846  page reclaims
                   0  page faults
                   0  swaps
                   0  block input operations
                   0  block output operations
                   0  messages sent
                   0  messages received
                   0  signals received
                  46  voluntary context switches
              263653  involuntary context switches
       4642704308270  instructions retired
       3061371599973  cycles elapsed
          8774542216  peak memory footprint
=== END exit 0 09:51:10
```
