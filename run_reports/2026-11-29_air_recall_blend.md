# Recall blend experiment

Run with `caffeinate -i .venv/bin/python scripts/recall_blend.py` on frozen split `1af2c75a20`.

The log-rank blend selected on Val-A reached Recall@50 of 0.176019 and a Val-B score of 0.197861. The submission threshold was 0.1987. Keep FINAL B.

```text
Val-A choice playlists: 2,501
linear Air=0.00 score=0.199888 recall=0.177634
linear Air=0.15 score=0.200077 recall=0.177818
linear Air=0.30 score=0.200130 recall=0.177869
linear Air=0.50 score=0.199994 recall=0.177924
linear Air=0.75 score=0.199071 recall=0.177122
linear Air=1.00 score=0.198356 recall=0.176589
log    Air=0.00 score=0.199888 recall=0.177634
log    Air=0.15 score=0.200015 recall=0.177729
log    Air=0.30 score=0.200403 recall=0.178123
log    Air=0.50 score=0.200210 recall=0.178120
log    Air=0.75 score=0.199619 recall=0.177839
log    Air=1.00 score=0.198356 recall=0.176589
rrf    Air=0.00 score=0.199888 recall=0.177634
rrf    Air=0.15 score=0.199976 recall=0.177663
rrf    Air=0.30 score=0.200289 recall=0.178044
rrf    Air=0.50 score=0.200252 recall=0.178158
rrf    Air=0.75 score=0.199670 recall=0.177870
rrf    Air=1.00 score=0.198356 recall=0.176589
Val-A score pick: ('log', 0.3)
Val-A recall pick: ('rrf', 0.5)
Val-A per-scenario picks: {'title_only': ('linear', 1.0), 'title_1': ('linear', 0.0), 'first5': ('rrf', 0.15), 'first10': ('rrf', 0.3), 'title_10': ('log', 0.3), 'title_25rand': ('linear', 0.3)}
  model                overall    title_only       title_1        first5       first10      title_10  title_25rand
  Pro FINAL B           0.1977        0.0996        0.1689        0.1971        0.1992        0.2012        0.3073
  Air FINAL-S2          0.1957        0.0982        0.1667        0.1935        0.1989        0.1990        0.3061
  Val-A score pick      0.1979        0.0996        0.1698        0.1953        0.1989        0.2018        0.3076
  Val-A recall pick     0.1975        0.0990        0.1688        0.1946        0.1999        0.2010        0.3086
  Per-scenario pick     0.1977        0.0982        0.1689        0.1959        0.1990        0.2018        0.3072
Pro FINAL B: score=0.197665 ndcg=0.225640 recall=0.175862
Air FINAL-S2: score=0.195724 ndcg=0.223814 recall=0.173899
Val-A score pick: score=0.197861 ndcg=0.225892 recall=0.176019
Val-A recall pick: score=0.197468 ndcg=0.225589 recall=0.175582
Per-scenario pick: score=0.197674 ndcg=0.225699 recall=0.175840
```
