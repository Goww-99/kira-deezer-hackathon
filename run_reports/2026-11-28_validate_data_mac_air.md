# Deezer data validation on MacBook Air (2026-11-28)

Branch `Kartikeya_2`, commit `d8abe21`, 16 GiB MacBook Air, profile `mac_air`.

```sh
caffeinate -i .venv/bin/python -m deezer_apc validate-data --config configs/mac_air.yaml
```

Validation passed in 192.4 seconds with peak RSS of 7.14 GiB. The archive contained 34 Parquet files, including the audio embeddings and provenance controls.

| Test scenario | Observed | Expected |
|---|---:|---:|
| `title_only` | 702 | 702 |
| `title_1` | 682 | 682 |
| `first5` | 710 | 710 |
| `first10` | 722 | 722 |
| `title_10` | 3,500 | 3,500 |
| `title_25rand` | 684 | 684 |
| `other` (controls) | 128 | 128 |

The loader retained 1,000,510 training playlists and 8,249,131 catalogue tracks. Metadata matched 99.89% of track occurrences in both train and test. Collaborative embedding coverage was 59.44%. Audio embedding coverage was 84.40% after projection from 1,024 to 128 dimensions.
