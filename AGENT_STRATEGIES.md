# Agent Strategy Playbook — Deezer Playlist Continuation

This document provides actionable modeling, feature-engineering, and execution strategies for AI agents working on the **Hackathon Unaite × Deezer (Track 2: Data Catalogue)** challenge, grounded in our verified dataset analysis ([0_dataset_analysis.ipynb](0_dataset_analysis.ipynb), [Deezer_Dataset_Analysis_and_Submission_Guide.pdf](Deezer_Dataset_Analysis_and_Submission_Guide.pdf)), official rules ([rules.md](rules.md)), and existing pipeline guides ([1_GUIDE.md](1_GUIDE.md)–[4_GUIDE.md](4_GUIDE.md)).

---

## 1. Core Facts & Constraints Agents Must Respect

- **Objective Metric:** Harmonic mean of $\text{NDCG@50}$ and $\text{Recall@50}$:
  $$\mathrm{Score} = \frac{2 \cdot \mathrm{NDCG@50} \cdot \mathrm{Recall@50}}{\mathrm{NDCG@50} + \mathrm{Recall@50}}$$
  - **Implication:** Top-10 ranking precision (`NDCG@50`) AND broad top-50 coverage (`Recall@50`) both matter. A two-stage **Candidate Generation (high Recall@200–500) → Learned Reranker (high NDCG@50)** architecture is ideal.
- **Submission Format & Budget:**
  - Single UTF-8 `.csv` (`playlist_id,rank,track_id`), **350,000 rows** (`7,000 × 50`), **50 distinct tracks** per playlist, **excluding all seed tracks**.
  - **1 submission/hour** limit; deadline **Sunday, Nov 29, 2026 at 12:00 PM**.
  - **Always validate locally on `Val-B`** before spending an hourly submission.
- **Critical Data Quirks Found in EDA:**
  1. **`popularity_rank` direction:** `1` = *least* popular, `1,000,000` = *most* popular (`0` = unranked). Do **not** invert this sign when computing popularity priors.
  2. **Extreme Long Tail:** Out of `8,306,919` unique tracks in `train_playlists` (`66,935,312` total occurrences), **55.59%** (`4,618,124`) appear in only **1** playlist, while the top **1%** of tracks account for **49.78%** of all plays and top **10%** account for **78.14%**.
  3. **High Metadata & Embedding Coverage:** `99.20%` of unique train tracks and `99.86%` of unique test seeds exist in `tracks_metadata` (`8,249,131` tracks), with **0% nulls** on `collaborative_embedding` (128-dim `int8`) and `collaborative_embedding_scale` (`float32`).
  4. **Sparse Lyrics:** `lyrics_id` and `lyrics_extract` are **75.84% null**. Do not rely on lyrics as a primary candidate generator.
  5. **Title Overlap:** `100%` of train playlists and `79.54%` of test playlists have non-empty titles; **96.08%** of non-empty test titles appear verbatim (lowercased) in train.

---

## 2. Scenario-Specific Modeling Strategies

The 7,000 test playlists split into 6 distinct evaluation scenarios. **Never use one-size-fits-all weights across scenarios** — tune/train per scenario:

| Scenario | Count | Share | Dominant Signal(s) | Recommended Agent Strategy |
|---|---:|---:|---|---|
| **`title_10`** (title + first 10) | 3,500 | **50.00%** | Ordered seeds + Title | **Highest-leverage slice.** Combine `ItemKNN`/`EASE` + `Cooc` + `SASRec` (order-aware) + `EmbKNN` (recency-weighted centroid) + `TitleExact`/`TitleEncoder` + `Artist`. |
| **`first10`** (10, no title) | 722 | 10.31% | Ordered seeds only | Zero title signal. Rely on `ItemKNN`, `EASE`, `Cooc`, `SASRec`, `EmbKNN`, and `Artist` co-occurrence. |
| **`first5`** (5, no title) | 710 | 10.14% | Short ordered seeds | Stronger reliance on `EmbKNN` (128-dim collaborative embeddings), `ItemKNN` with popularity damping ($\beta \approx 0.9$), `Artist`, and `SASRec`. |
| **`title_only`** (0 seeds) | 702 | 10.03% | Title only | **Pure cold-start.** Exact lowercased title lookup (`TitleExactGen`, covers ~96% of titles) + semantic/TF-IDF title matching (`TitleEncoderGen`) for the unseen ~4% + global `PopularityGen` fallback. |
| **`title_25rand`** (25 random) | 684 | 9.77% | Unordered rich seeds + Title | **Order is random!** Disable recency decay in `EmbKNN` (use uniform mean of the 25 seed embeddings) and do not over-weight last-track features. `EASE` + `UserKNN` + `ItemKNN` shine here. |
| **`title_1`** (title + 1st track) | 682 | 9.74% | Title + 1 seed | Blend `TitleExact`/`TitleEncoder` heavily with 1-hop `ItemKNN`, `EmbKNN` nearest neighbors of the single seed, and `ArtistGen` (same-artist popular tracks). |

---

## 3. High-Leverage Improvements by Pipeline Stage

### Stage A: Candidate Generation (`1_baseline.ipynb` → `2_modern_ensemble.ipynb`)
1. **Maximize Candidate Recall First:**
   - Monitor `candidate_recall` per scenario on `Val-B` before tuning rankers. If true tracks aren't in the candidate pool, no ranker can recover them.
   - Because **7.20%** of unique test seeds do *not* appear in `train_playlists` (yet **99.86%** are in `tracks_metadata`), `EmbKNNGen` (using dequantized `collaborative_embedding * collaborative_embedding_scale`) and `ArtistGen` are essential to bridge unseen or single-occurrence seeds.
2. **Normalize Titles Carefully:**
   - Top titles are short genre/mood tokens (`rock`, `rap`, `funk`, `reggae`, `chill`, `gospel`, `sertanejo`, `soirée`). Normalize accents/whitespace/punctuation when building `TitleExactGen`, and use `TitleEncoderGen` (sentence-transformers or char/word TF-IDF) for the ~3.92% unseen test titles.
3. **Optional Audio Embeddings (`--include-audio`):**
   - Not downloaded by default; if GPU/disk allows, `download-datasets.py --include-audio` adds `audio_embedding` which can be wired into `EmbKNNGen` (`audio` scout) for additional diversity on cold/rare tracks.

### Stage B: Feature Engineering & Learned Reranking (`3_learned_ranker.ipynb`)
1. **Playlist-Track Coherence Features:**
   - Playlist length vs. artist diversity (`nb_distinct_artists / nb_tracks`, median `~0.51–0.75`) varies strongly. Include `artist_share` (fraction of seeds by candidate's artist) and `album_share` / `album_match` so the ranker knows when a playlist is artist/album-focused vs. diverse.
   - Compute `cos_mean`, `cos_max`, `cos_last` (for ordered scenarios), and `fit = cos_mean - plist_hom` using the L2-normalized 128-dim collaborative embeddings.
2. **Scout Agreement & Rank Features:**
   - Keep `s_<scout>`, `z_<scout>` (within-playlist z-score), `r_<scout>` (within-playlist rank), `n_gens_top50`, and `best_rank`.
3. **Ranker Ensembling:**
   - Train both **LightGBM (`LambdaRank`, NDCG@50)** and **CatBoost (`YetiRank`, NDCG:top=50)** on `Val-A`, early-stop on `Val-B`, and compare against `rank_average` of multiple rankers on `Val-B`.

### Stage C: Sequence Modeling (`4_sequence_model.ipynb`)
- **70.2%** of test playlists (`title_1`, `first5`, `first10`, `title_10`) provide tracks **in order**.
- Train `SASRec` with `target="future"` (predicting a random later track rather than only the immediate next track) so it captures playlist trajectory without over-focusing on the last song.
- Skip/zero out `SASRec` on `title_only`, and test whether `SASRec` helps or hurts `title_25rand` (where seeds are random, not ordered).

---

## 4. Agent Execution Checklist

1. **Follow existing order:** Run `1_baseline.ipynb` → `2_modern_ensemble.ipynb` → `3_learned_ranker.ipynb` → `4_sequence_model.ipynb` (using shared `cache/<tag>/validation.pkl` so all scores are directly comparable on `Val-B`).
2. **Verify every submission CSV before uploading:**
   - Exact row count: `350,000` data rows + header `playlist_id,rank,track_id`.
   - `7,000` unique `playlist_id`s, each with ranks `1..50`, `50` unique `track_id`s, and `0` overlap with input seeds.
3. **Track experiments:** Log every `Val-B` score (`NDCG@50`, `Recall@50`, Harmonic Mean, and per-scenario breakdown) before deciding whether to submit.
4. **Git hygiene:** Never commit `dataset/`, `cache/`, or large `.csv` submission files to Git.
