# Air album and artist injection

Commit `2b5029a`, preset `mac_air`. Both injector tests passed.

```sh
caffeinate -i .venv/bin/python scripts/inject_mates.py --config configs/mac_air.yaml --input outputs/exports/ranks_mac_m4pro_final_20261129-065949.parquet
```

```text
input mac_m4pro_final: Val-B 0.1977 on its machine, 0.1977 here
share of ALL hidden tracks that are album / artist mates of a seed, by export position:
  scenario        hidden       album top50      album 51-300     album missing      artist top50     artist 51-300    artist missing
  first10         48,487             3.04%             1.27%             0.95%             5.11%             4.10%             4.93%
  first5          45,605             2.43%             0.55%             0.74%             4.62%             2.80%             3.41%
  title_1         45,263             1.43%             0.30%             0.46%             3.09%             1.88%             2.64%
  title_10       225,750             2.26%             0.87%             1.12%             4.63%             3.78%             5.44%
  title_25rand    43,629             8.65%             3.49%             6.19%            13.40%             9.52%            15.07%
  title_only      49,726             0.00%             0.00%             0.00%             0.00%             0.00%             0.00%

album: 97,521 candidate mates; Val-A base 0.1999 -> global (3, 12, 5) (m, N, P) 0.2035; per scenario {'title_only': (3, 12, 5), 'title_1': (3, 12, 5), 'first5': (2, 12, 5), 'first10': (3, 12, 5), 'title_10': (3, 12, 5), 'title_25rand': (3, 12, 5)} (11s)
  top-5 global rules on Val-A: (3, 12, 5) 0.2035, (3, 12, 15) 0.2034, (5, 12, 5) 0.2033, (3, 12, 25) 0.2033, (3, 8, 5) 0.2032
Val-B after album:
  model           overall    title_only       title_1        first5       first10      title_10  title_25rand
  before           0.1977        0.0996        0.1689        0.1971        0.1992        0.2012        0.3073
  global           0.1997        0.0996        0.1689        0.1979        0.1992        0.2031        0.3168
  per scenario     0.1996        0.0996        0.1689        0.1970        0.1992        0.2031        0.3168

artist: 129,995 candidate mates; Val-A base 0.2035 -> global (0, 0, 0) (m, N, P) 0.2035; per scenario {'title_only': (0, 0, 0), 'title_1': (0, 0, 0), 'first5': (0, 0, 0), 'first10': (0, 0, 0), 'title_10': (0, 0, 0), 'title_25rand': (0, 0, 0)} (11s)
  top-5 global rules on Val-A: (0, 0, 0) 0.2035, (5, 1, 45) 0.2034, (5, 1, 35) 0.2034, (5, 1, 25) 0.2033, (5, 1, 15) 0.2033
Val-B after artist:
  model           overall    title_only       title_1        first5       first10      title_10  title_25rand
  before           0.1997        0.0996        0.1689        0.1979        0.1992        0.2031        0.3168
  global           0.1997        0.0996        0.1689        0.1979        0.1992        0.2031        0.3168
  per scenario     0.1997        0.0996        0.1689        0.1979        0.1992        0.2031        0.3168
  artist: no Val-B gain -> not used

Injection on Val-B: SCORE 0.1997 | NDCG@50 0.2271 | Recall@50 0.1781 (4,999 playlists)
  scenario         score    ndcg  recall  playlists
  title_only      0.0996  0.1186  0.0859        501
  title_1         0.1689  0.2048  0.1437        487
  first5          0.1979  0.2290  0.1742        507
  first10         0.1992  0.2240  0.1793        516
  title_10        0.2031  0.2279  0.1832      2,500
  title_25rand    0.3168  0.3578  0.2843        488
rules used: {'album': ((3, 12, 5), None)}
test: album injected 4,197 tracks

VERDICT: NEW BEST 0.1997 (+0.0020 vs export) -> submit /Users/kartikeyashaha/kira-deezer-hackathon/outputs/submissions/submission_inject_20261129-090824.csv
submission: 350,000 rows | 7,000 evaluated playlists
Elapsed 673s
```
