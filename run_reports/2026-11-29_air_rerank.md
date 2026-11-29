# Air top-150 export rerank

Run on MacBook Air 16 GB at `598b800`, preset `mac_air`, frozen split `1af2c75a20`. Both rerank tests passed.

```sh
caffeinate -i .venv/bin/python scripts/rerank_export.py --config configs/mac_air.yaml --input outputs/exports/ranks_mac_m4pro_final_20261129-065949.parquet --k 150
```

```text
input mac_m4pro_final: Val-B 0.1977 on its machine, 0.1977 here
validation signals: 7,500 playlists
  signals: 2,000/7,500 playlists (8s)
  signals: 4,000/7,500 playlists (17s)
  signals: 6,000/7,500 playlists (25s)
Val-A choice (2,501 playlists): base 0.1999 -> 0.2001 with {'nb_max': 0.05, 'nb_vote': 0.0, 'prf': 0.0}
    {'nb_max': 0.0, 'nb_vote': 0.0, 'prf': 0.0}  0.1999
    {'nb_max': 0.05, 'nb_vote': 0.0, 'prf': 0.0}  0.2001
    {'nb_max': 0.1, 'nb_vote': 0.0, 'prf': 0.0}  0.2000
    {'nb_max': 0.2, 'nb_vote': 0.0, 'prf': 0.0}  0.1997
    {'nb_max': 0.3, 'nb_vote': 0.0, 'prf': 0.0}  0.1990
    {'nb_max': 0.5, 'nb_vote': 0.0, 'prf': 0.0}  0.1975
    {'nb_max': 0.8, 'nb_vote': 0.0, 'prf': 0.0}  0.1951
    {'nb_max': 0.05, 'nb_vote': 0.05, 'prf': 0.0}  0.1992
    {'nb_max': 0.05, 'nb_vote': 0.1, 'prf': 0.0}  0.1983
    {'nb_max': 0.05, 'nb_vote': 0.2, 'prf': 0.0}  0.1978
    {'nb_max': 0.05, 'nb_vote': 0.3, 'prf': 0.0}  0.1967
    {'nb_max': 0.05, 'nb_vote': 0.5, 'prf': 0.0}  0.1949
    {'nb_max': 0.05, 'nb_vote': 0.8, 'prf': 0.0}  0.1920
    {'nb_max': 0.05, 'nb_vote': 0.0, 'prf': 0.05}  0.1994
    {'nb_max': 0.05, 'nb_vote': 0.0, 'prf': 0.1}  0.1986
    {'nb_max': 0.05, 'nb_vote': 0.0, 'prf': 0.2}  0.1968
    {'nb_max': 0.05, 'nb_vote': 0.0, 'prf': 0.3}  0.1949
    {'nb_max': 0.05, 'nb_vote': 0.0, 'prf': 0.5}  0.1908
    {'nb_max': 0.05, 'nb_vote': 0.0, 'prf': 0.8}  0.1866
    {'nb_max': 0.0, 'nb_vote': 0.0, 'prf': 0.0}  0.1999
    {'nb_max': 0.1, 'nb_vote': 0.0, 'prf': 0.0}  0.2000
    {'nb_max': 0.2, 'nb_vote': 0.0, 'prf': 0.0}  0.1997
    {'nb_max': 0.3, 'nb_vote': 0.0, 'prf': 0.0}  0.1990
    {'nb_max': 0.5, 'nb_vote': 0.0, 'prf': 0.0}  0.1975
    {'nb_max': 0.8, 'nb_vote': 0.0, 'prf': 0.0}  0.1951
    {'nb_max': 0.05, 'nb_vote': 0.05, 'prf': 0.0}  0.1992
    {'nb_max': 0.05, 'nb_vote': 0.1, 'prf': 0.0}  0.1983
    {'nb_max': 0.05, 'nb_vote': 0.2, 'prf': 0.0}  0.1978
    {'nb_max': 0.05, 'nb_vote': 0.3, 'prf': 0.0}  0.1967
    {'nb_max': 0.05, 'nb_vote': 0.5, 'prf': 0.0}  0.1949
    {'nb_max': 0.05, 'nb_vote': 0.8, 'prf': 0.0}  0.1920
    {'nb_max': 0.05, 'nb_vote': 0.0, 'prf': 0.05}  0.1994
    {'nb_max': 0.05, 'nb_vote': 0.0, 'prf': 0.1}  0.1986
    {'nb_max': 0.05, 'nb_vote': 0.0, 'prf': 0.2}  0.1968
    {'nb_max': 0.05, 'nb_vote': 0.0, 'prf': 0.3}  0.1949
    {'nb_max': 0.05, 'nb_vote': 0.0, 'prf': 0.5}  0.1908
    {'nb_max': 0.05, 'nb_vote': 0.0, 'prf': 0.8}  0.1866

Val-B comparison:
  model     overall    title_only       title_1        first5       first10      title_10  title_25rand
  export     0.1977        0.0996        0.1689        0.1971        0.1992        0.2012        0.3073
  rerank     0.1979        0.0996        0.1690        0.1966        0.1996        0.2014        0.3086
Rerank on Val-B: SCORE 0.1979 | NDCG@50 0.2259 | Recall@50 0.1761 (4,999 playlists)
  scenario         score    ndcg  recall  playlists
  title_only      0.0996  0.1186  0.0859        501
  title_1         0.1690  0.2047  0.1440        487
  first5          0.1966  0.2275  0.1731        507
  first10         0.1996  0.2249  0.1794        516
  title_10        0.2014  0.2266  0.1812      2,500
  title_25rand    0.3086  0.3530  0.2741        488

VERDICT: NOT better (+0.0002 on Val-B; margin 0.001) -> keep the export's submission
Elapsed 49s
```
