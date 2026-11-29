# Air album injection v3

Run at commit `c9fcb72` on MacBook Air with preset `mac_air`.

```sh
.venv/bin/python -m pytest -q tests/test_inject_mates.py
caffeinate -i .venv/bin/python scripts/inject_mates.py --config configs/mac_air.yaml --input outputs/exports/ranks_mac_m4pro_final_20261129-065949.parquet --sources album,album_last2,album_last3 --fixed album=3,12,5 --beat 0.1997
```

```text
....                                                                     [100%]
=============================== warnings summary ===============================
tests/test_inject_mates.py::test_inject_end_to_end
  /Users/kartikeyashaha/kira-deezer-hackathon/.venv/lib/python3.13/site-packages/joblib/externals/loky/backend/context.py:134: UserWarning: Could not find the number of physical cores for the following reason:
  invalid literal for int() with base 10: ''
  Returning the number of logical cores instead. You can silence this warning by setting LOKY_MAX_CPU_COUNT to the number of cores you want to use.
    warnings.warn(

-- Docs: https://docs.pytest.org/en/stable/how-to/capture-warnings.html
4 passed, 1 warning in 5.97s
input mac_m4pro_final: Val-B 0.1977 on its machine, 0.1977 here
share of ALL hidden tracks that are album / artist mates of a seed, by export position:
  scenario        hidden       album top50      album 51-300     album missing album_last2 top50album_last2 51-300album_last2 missing album_last3 top50album_last3 51-300album_last3 missing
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

album_last2 protect<300: 54,997 candidate mates; Val-A base 0.2035 -> global (2, 20, 0) (m, N, P) 0.2055; per scenario {'title_only': (2, 20, 0), 'title_1': (2, 20, 0), 'first5': (2, 20, 0), 'first10': (2, 20, 0), 'title_10': (2, 20, 0), 'title_25rand': (2, 20, 0)} (7s)
  top-5 global rules on Val-A: (2, 20, 0) 0.2055, (2, 12, 0) 0.2054, (2, 20, 2) 0.2053, (2, 12, 2) 0.2052, (2, 20, 5) 0.2052
album_last2: chosen on Val-A protect<300, rule (2, 20, 0)
Val-B after album_last2:
  model           overall    title_only       title_1        first5       first10      title_10  title_25rand
  before           0.1997        0.0996        0.1689        0.1979        0.1992        0.2031        0.3168
  global           0.2003        0.0996        0.1689        0.1980        0.2005        0.2041        0.3168
  per scenario     0.2003        0.0996        0.1689        0.1980        0.2005        0.2041        0.3168

album_last3 protect<300: 79,166 candidate mates; Val-A base 0.2055 -> global (3, 20, 0) (m, N, P) 0.2056; per scenario {'title_only': (3, 20, 0), 'title_1': (3, 20, 0), 'first5': (3, 20, 0), 'first10': (3, 20, 0), 'title_10': (3, 20, 0), 'title_25rand': (3, 20, 0)} (7s)
  top-5 global rules on Val-A: (3, 20, 0) 0.2056, (3, 20, 2) 0.2056, (3, 20, 5) 0.2056, (3, 12, 0) 0.2056, (3, 12, 2) 0.2056
album_last3: chosen on Val-A protect<300, rule (3, 20, 0)
Val-B after album_last3:
  model           overall    title_only       title_1        first5       first10      title_10  title_25rand
  before           0.2003        0.0996        0.1689        0.1980        0.2005        0.2041        0.3168
  global           0.2004        0.0996        0.1689        0.1980        0.2005        0.2043        0.3168
  per scenario     0.2004        0.0996        0.1689        0.1980        0.2005        0.2043        0.3168

Injection on Val-B: SCORE 0.2004 | NDCG@50 0.2279 | Recall@50 0.1788 (4,999 playlists)
  scenario         score    ndcg  recall  playlists
  title_only      0.0996  0.1186  0.0859        501
  title_1         0.1689  0.2048  0.1437        487
  first5          0.1980  0.2289  0.1744        507
  first10         0.2005  0.2257  0.1803        516
  title_10        0.2043  0.2291  0.1843      2,500
  title_25rand    0.3168  0.3578  0.2843        488
rules used: {'album': ((3, 12, 5), None, 300), 'album_last2': ((2, 20, 0), None, 300), 'album_last3': ((3, 20, 0), None, 300)}
vs current best 0.1997: +0.0007
test: album injected / promoted 4,197 tracks
test: album_last2 injected / promoted 908 tracks
test: album_last3 injected / promoted 24 tracks

VERDICT: NEW BEST 0.2004 (+0.0027 vs export) -> submit /Users/kartikeyashaha/kira-deezer-hackathon/outputs/submissions/submission_inject_20261129-095027.csv
submission: 350,000 rows | 7,000 evaluated playlists
Elapsed 718s
```
