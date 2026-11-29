# Run report — FINAL RUN on the M4 Pro (2026-11-29, step 3 of 3)

**Status: RUNNING** (started about 01:35). This section is written before the start, as asked; the results follow when it ends.

## Command

```bash
caffeinate -i python -m deezer_apc run --level 5 --config configs/mac_m4pro.yaml \
  --set plus.tag=_final \
  --set "plus.generators=[pop, title, title_enc, cooc, item_knn, user_knn, ease, emb, audio, artist, rp3, svd]" \
  --set plus.ranker_playlists=45000 \
  --set ranking.lgbm_bag=3 --set ranking.catboost_bag=2 \
  --set "ranking.zoo=[{lgbm_truncation_level: 200}, {catboost_loss: QuerySoftMax}]" \
  --set data.audio_center=true
```

Commit `186bf49` (code = e2671f8). All overrides were checked with `load_settings` before starting:
- zoo parsed as two dicts;
- audio_dim 128, n_cand 200;
- preset values in effect: `sasrec_features` true, `epochs` 10, `lambdarank`, `per_scenario` true.

## Why each part (rules in RUNNING.md "FINAL RUN on the M4 Pro")

| Part | Rule | Evidence | Decision |
|---|---|---|---|
| `ranking.zoo` | 2 best tune-5 variants by Recall with overall ≥ current − 0.0005 (0.1952 − 0.0005 = 0.1947) | tune 5 recall (`2026-11-29_tune5_recall_mac_m4pro.md`): `lgbm_truncation_level=200` Recall **0.1742** / overall 0.1953; `catboost_loss=QuerySoftMax` Recall **0.1742** / 0.1952. Next: truncation 100 0.1741, RecallAt 0.1740, PairLogit 0.1739 | `[{lgbm_truncation_level: 200}, {catboost_loss: QuerySoftMax}]` |
| `data.audio_center=true` | fix beats "pipeline now" by ≥ 0.03 overlap@50 at dim 128 | audio study: 0.983 against 0.916 (**+0.067**) | **added** |
| `data.audio_dim=256` | centred 256 beats centred 128 by ≥ 0.03 | 0.986 against 0.983 (+0.003) | not added (128) |
| `candidates.n_cand=250` | best tune-5 variant R@200 ≥ 0.8 × pool | truncation 100: R@200 0.3071 against 0.8 × 0.3905 = 0.3124 (0.786 × pool) | not added (200) |
| base (always) | `plus.tag=_final`, generators incl. `svd`, 45k ranker playlists, LightGBM × 3, CatBoost × 2 | RUNNING.md | as given |

**Expected:** ~3.5–4.5 h, plus ~15–25 min for the dataset re-read with `audio_center`. Peak RAM ~10–14 GB. If swap grows:
Ctrl+C, add `--set plus.chunk_playlists=2500`, restart.

Reference to beat: level 5 + SASRec, Val-B **0.1951**. The VERDICT gate needs > +0.001 over the best earlier
level-5/6 row in `outputs/experiments.csv`.

## Results

_Pending: filled in when the run ends._
