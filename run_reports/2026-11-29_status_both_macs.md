# Status — both Macs, 2026-11-29 (~08:45)

Same file on `Kartikeya` (MacBook Pro) and `Kartikeya_2` (MacBook Air). Frozen split `1af2c75a20`.

## Submission to keep selected

**`submission_final_b.csv`** — Pro FINAL B, Val-B **0.1977**, public leaderboard **0.197** (NDCG 0.239, Recall 0.168).
Public leaderboard: 7th; top teams 0.210.

## Everything tried since FINAL B (all flat)

| Experiment | Machine | Val-B | vs FINAL B | Report |
|---|---|---|---|---|
| FINAL B (current best) | Pro | **0.1977** | — | `2026-11-29_final_b_mac_m4pro.md` |
| FINAL D (stage-2 reranker) | Pro | 0.1974 | -0.0003 | `2026-11-29_final_d_mac_m4pro.md` |
| FINAL C-light (original level-5 frames + late features) | Pro | 0.1971 | -0.0006 | `2026-11-29_final_c_mac_m4pro.md` |
| Air FINAL-S2 (stage 2, 25k ranker) | Air | 0.1957 | -0.0020 | `2026-11-29_air_final_s2.md` |
| `blend` Pro FINAL B + Air FINAL-S2 | Air | 0.1975 | -0.0002 | `2026-11-29_air_blend.md` |
| recall blend (linear / log / RRF), Val-A pick | Air | 0.1979 | +0.0002 | `2026-11-29_air_recall_blend.md` |
| RRF of uploaded submissions (FB + L5s + L5) | laptop | — | public 0.197 (same) | — |
| `rerank_export.py` k=150 (nb_max 0.05; nb_vote / prf hurt) | Air | 0.1979 | +0.0002 | `2026-11-29_air_rerank.md` |

## FINAL DECISION (08:50)

The rerank was the last new-signal experiment and it is flat too: near-duplicate neighbours help only at the
smallest weight, the sharp neighbour vote and the top-10 similarity lower Val-A at every weight (the rankers
already carry user-kNN / embedding signals). **No further runs. Keep `submission_final_b.csv` selected.**
The Pro's k=300 rerank is cancelled (same signals, a wider window cannot change this).

**Reading:** every reranking or blend of the existing rankers lands within ±0.0003. The two rankers share the same
generators and features, so combining them adds nothing. Only a *new signal* can move the score.

## Next and last experiment: `scripts/rerank_export.py` (not run yet)

Post-hoc rerank of the FINAL B export's top-k with three signals no ranker sees: `nb_max` (best seed-overlap share of
a training playlist containing the candidate: near-duplicate playlists), `nb_vote` (share^4-weighted neighbour
vote) and `prf` (mean collab cosine to the export's own top 10; also helps title_only). Weights chosen on Val-A
choice playlists, measured on Val-B. It writes a submission only if Val-B beats the export by 0.001.
No retraining: ~10-25 min.

| Machine | Command | Window |
|---|---|---|
| Air | `.venv/bin/python scripts/rerank_export.py --config configs/mac_air.yaml --input outputs/exports/ranks_mac_m4pro_final_20261129-065949.parquet --k 150` | top 150 |
| Pro | `python scripts/rerank_export.py --config configs/mac_m4pro.yaml --input outputs/exports/ranks_mac_m4pro_final_20261129-065949.parquet --k 300` | top 300 |

## Upload rule

Upload a `submission_rerank_*.csv` only if its Val-B is **>= 0.1987**; if both Macs pass, the higher one.
Otherwise keep `submission_final_b.csv` selected. Never select a file that was not checked on Val-B.

## UPDATE 09:35 — album injection (new candidates) is the first real gain

| Experiment | Machine | Val-B | vs FINAL B | Public | Report |
|---|---|---|---|---|---|
| **album injection v1** (`inject_mates.py`, rule m=3 N=12 P=5) | Air | **0.1997** | **+0.0020** (Val-A +0.0036) | 0.197 (NDCG 0.238 / R 0.167) | `2026-11-29_air_inject.md` |
| blend FINAL B + D + C-light | Pro | 0.1980 | +0.0003 | — | `2026-11-29_blend_mac_m4pro.md` |

`album_check.py` (Pro, `2026-11-29_pro_album_check.md`): album concentration of the seeds is the same in test and
validation (within ~0.03 per scenario); the rule injects ~25% fewer tracks per test playlist (the test export already
holds more album-mates). Expected test gain ~+0.0015; the flat public score is within the noise of the public subset.

**DECISION:** select `submission_inject_20261129-090824.csv` (v1) for the final ranking. Replace it with the v2
submission only if v2's "vs current best 0.1997" is >= +0.0005. Blends of the rankers (incl. FINAL E) stay out:
every one so far is within +0.0003.

## UPDATE 09:40 — album injection v2: +0.0004 over v1 -> keep v1

v2 (`2026-11-29_air_inject_v2.md`): rule m=4, N=50, P=0 (no promotion: protect<300 best on Val-A), Val-A 0.2048,
**Val-B 0.2001 (+0.0004 vs v1 0.1997)**, 2,232 test tracks injected (v1: 4,197). Below the +0.0005 rule, its Val-A
is inflated by choosing among ~300 rules, it injects at the very top (position 0), and title_25rand is lower than v1.

**FINAL PICK: `submission_inject_20261129-090824.csv` (v1, Val-B 0.1997).** No more experiments.

## UPDATE 10:00 — v3 (album of the last seeds, on top of fixed v1): below the +0.0010 bar -> keep v1

| Run | Val-A | Val-B | vs v1 | Report |
|---|---|---|---|---|
| v1 rebuilt (`--fixed album=3,12,5`), both Macs | 0.2035 | 0.1997 | sanity OK | — |
| Air: + album_last2 (2, 20, 0) + album_last3 (3, 20, 0) | 0.2056 | **0.2004** | +0.0007 | `2026-11-29_air_inject_v3.md` |
| Pro: + album_last1 | no gain | 0.1997 | 0 | `2026-11-29_pro_inject_v3.md` |
| Pro: + album_last5 (2, 12, 20) | 0.2042 | 0.1995 | -0.0002 | `2026-11-29_pro_inject_v3.md` |

album_last2 gains where expected (first10 +0.0013, title_10 +0.0010) but +0.0007 is below the +0.0010 bar set for
the last upload; album_last5 shows Val-A gains of this size do not hold on Val-B; it also injects at position 0.
Known cosmetic issue: the diagnostic table repeats the plain album columns for album_last<L> (scores unaffected).

**FINAL PICK (unchanged): `submission_inject_20261129-090824.csv` (v1, Val-B 0.1997).** End of experiments.
