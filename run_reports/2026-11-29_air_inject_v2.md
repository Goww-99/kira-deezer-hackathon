# Air album injection v2

Run at commit `c2a8f5c` on MacBook Air with preset `mac_air`.

```sh
.venv/bin/python -m pytest -q tests/test_inject_mates.py
caffeinate -i .venv/bin/python scripts/inject_mates.py --config configs/mac_air.yaml --input outputs/exports/ranks_mac_m4pro_final_20261129-065949.parquet --beat 0.1997
```

```text
..                                                                       [100%]
=============================== warnings summary ===============================
tests/test_inject_mates.py::test_inject_end_to_end
  /Users/kartikeyashaha/kira-deezer-hackathon/.venv/lib/python3.13/site-packages/joblib/externals/loky/backend/context.py:134: UserWarning: Could not find the number of physical cores for the following reason:
  invalid literal for int() with base 10: ''
  Returning the number of logical cores instead. You can silence this warning by setting LOKY_MAX_CPU_COUNT to the number of cores you want to use.
    warnings.warn(

-- Docs: https://docs.pytest.org/en/stable/how-to/capture-warnings.html
2 passed, 1 warning in 3.51s
input mac_m4pro_final: Val-B 0.1977 on its machine, 0.1977 here
share of ALL hidden tracks that are album / artist mates of a seed, by export position:
  scenario        hidden       album top50      album 51-300     album missing
  first10         48,487             3.04%             1.27%             0.95%
  first5          45,605             2.43%             0.55%             0.74%
  title_1         45,263             1.43%             0.30%             0.46%
  title_10       225,750             2.26%             0.87%             1.12%
  title_25rand    43,629             8.65%             3.49%             6.19%
  title_only      49,726             0.00%             0.00%             0.00%

album protect<300: 226,013 candidate mates; Val-A base 0.1999 -> global (4, 50, 0) (m, N, P) 0.2048; per scenario {'title_only': (4, 50, 0), 'title_1': (4, 50, 0), 'first5': (2, 50, 2), 'first10': (8, 20, 0), 'title_10': (4, 50, 0), 'title_25rand': (4, 50, 0)} (10s)
  top-5 global rules on Val-A: (4, 50, 0) 0.2048, (5, 50, 0) 0.2047, (4, 30, 0) 0.2046, (4, 50, 2) 0.2046, (5, 30, 0) 0.2045

album protect<50: 259,799 candidate mates; Val-A base 0.1999 -> global (5, 50, 5) (m, N, P) 0.2038; per scenario {'title_only': (5, 50, 5), 'title_1': (5, 50, 5), 'first5': (5, 50, 5), 'first10': (8, 30, 0), 'title_10': (5, 50, 5), 'title_25rand': (4, 50, 5)} (10s)
  top-5 global rules on Val-A: (5, 50, 5) 0.2038, (5, 50, 2) 0.2038, (5, 50, 0) 0.2038, (5, 50, 10) 0.2037, (5, 30, 0) 0.2037

album protect<20: 269,277 candidate mates; Val-A base 0.1999 -> global (5, 50, 5) (m, N, P) 0.2038; per scenario {'title_only': (5, 50, 5), 'title_1': (5, 50, 5), 'first5': (5, 50, 5), 'first10': (8, 50, 0), 'title_10': (5, 50, 5), 'title_25rand': (4, 50, 10)} (10s)
  top-5 global rules on Val-A: (5, 50, 5) 0.2038, (5, 50, 10) 0.2037, (5, 50, 2) 0.2037, (5, 30, 5) 0.2036, (5, 30, 2) 0.2035
album: chosen on Val-A protect<300, rule (4, 50, 0)
Val-B after album:
  model           overall    title_only       title_1        first5       first10      title_10  title_25rand
  before           0.1977        0.0996        0.1689        0.1971        0.1992        0.2012        0.3073
  global           0.2001        0.0996        0.1689        0.1983        0.2004        0.2041        0.3148
  per scenario     0.1997        0.0996        0.1689        0.1953        0.1996        0.2041        0.3148

Injection on Val-B: SCORE 0.2001 | NDCG@50 0.2280 | Recall@50 0.1783 (4,999 playlists)
  scenario         score    ndcg  recall  playlists
  title_only      0.0996  0.1186  0.0859        501
  title_1         0.1689  0.2048  0.1437        487
  first5          0.1983  0.2295  0.1746        507
  first10         0.2004  0.2258  0.1801        516
  title_10        0.2041  0.2294  0.1838      2,500
  title_25rand    0.3148  0.3566  0.2817        488
rules used: {'album': ((4, 50, 0), None, 300)}
vs current best 0.1997: +0.0004
test: album injected / promoted 2,232 tracks

VERDICT: NEW BEST 0.2001 (+0.0024 vs export) -> submit /Users/kartikeyashaha/kira-deezer-hackathon/outputs/submissions/submission_inject_20261129-093116.csv
submission: 350,000 rows | 7,000 evaluated playlists
Elapsed 942s
```
