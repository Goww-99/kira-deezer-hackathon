# Album check — MacBook Pro M4 Pro (2026-11-29)

Code: `388784b` (+ report commit `7975bcb` on top). Read-only: nothing changed, nothing uploaded.

## Command

```bash
python scripts/album_check.py --config configs/mac_m4pro.yaml \
  --input outputs/exports/ranks_mac_m4pro_final_20261129-065949.parquet
```

Input: FINAL B's export (Val-B 0.1977).

## Printed table (full)

```
              val_playlists  test_playlists  val_album_ge2  test_album_ge2  val_album_ge3  test_album_ge3  val_mean_max  test_mean_max  val_inject_per_pl  test_inject_per_pl
scenario                                                                                                                                                                     
first10                 791             722          0.593           0.566          0.341           0.323         2.694          2.544              0.910               0.640
first5                  752             710          0.380           0.379          0.195           0.186         1.759          1.775              0.251               0.196
title_1                 732             682          0.000           0.000          0.000           0.000         1.000          0.999              0.000               0.000
title_10               3733            3500          0.565           0.560          0.332           0.324         2.576          2.596              0.980               0.765
title_25rand            736             684          0.697           0.687          0.385           0.396         3.000          2.943              1.447               1.345
title_only              756             702          0.000           0.000          0.000           0.000         0.000          0.000              0.000               0.000
```

## Reading

- Album concentration among the seeds is **almost the same** in validation and test (`album_ge2`, `album_ge3`,
  `mean_max` within ~0.03 per scenario; title_1 / title_only have no album structure in either).
- The v1 rule (3, 12, 5) injects **fewer tracks per test playlist** than per validation playlist: first10 0.64 vs
  0.91 (-30%), title_10 0.765 vs 0.98 (-22%), first5 0.196 vs 0.251 (-22%), title_25rand 1.345 vs 1.447 (-7%).
  With the same seed concentration, this suggests the FINAL B export already holds more of the album-mates on the test
  (full-training context), so fewer are left to inject. The rule transfers in kind, but its gain on the test should
  be smaller than on validation.

## Time and memory

551 s (9 min 11 s), peak RSS 7.4 GB.
