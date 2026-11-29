# Trisha title-and-prefix replay

This no-training experiment looks up historical playlists with the same normalized title and opening
tracks. A historical example must also share at least eight of the ten visible tracks. Its continuation
votes for tracks to insert ahead of the cached Level 2 ranking. The method excludes all frozen validation
playlists from history, chooses the insertion count on Val-A, and measures it on Val-B.

Real-data split `1af2c75a20`, `title_10` only, 2,500 Val-B playlists.

| Shared opening tracks | Matched playlists | Challenge score | Recall@50 |
|---:|---:|---:|---:|
| Cached Level 2 baseline | — | 0.16711 | 0.15042 |
| 10 | 34 | 0.16820 | 0.15131 |
| 7 | 39 | 0.16827 | 0.15136 |
| 5 | 42 | 0.16830 | 0.15135 |

The result shows that matching complete playlist context can recover useful continuations, but the
five-track variant covers only 1.68% of this scenario. The score is a local Level 2 result. We did
not measure a gain on FINAL B or the private leaderboard and did not change the submission.

From the repo root, with the project installed:

```bash
python scripts/check_prefix_replay.py data/cache/mac_m4pro
```

Pass the cache directory containing `dataset`, `validation`, and `level2`. The command prints validation
metrics and leaves the cache and submission files untouched.
