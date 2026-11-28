# Deezer Playlist Continuation — 20-Hour Winning Guide

## The challenge in one page

You must predict the hidden tracks of 7,000 partial playlists: 50 ranked, distinct tracks per playlist, never repeating a track you were given. The task mirrors the RecSys Challenge 2018 (Spotify Million Playlist Dataset), so its winning recipes transfer almost directly.

**Data you get**

| File | Use |
| --- | --- |
| playlists/train | Complete playlists: training data and the source of your local validation set |
| playlists/test-input | The 7,000 partial playlists to complete (single small file) |
| tracks/tracks_metadata | Title, artist, popularity_rank, int8 collaborative embedding + scale |
| embeddings-audio | Optional int8 audio embeddings + scale (use for rare tracks) |

Embeddings are stored as codes in −127..127 plus one float scale per track; the real vector is codes × scale. Keep all IDs as strings.

**The six test scenarios**

| Scenario | Playlists | Share of test | Main signal |
| --- | --- | --- | --- |
| Title + first 10 tracks | 3,500 | 50% | Tracks + title |
| First 10 tracks, no title | 722 | 10% | Tracks |
| First 5 tracks, no title | 710 | 10% | Tracks |
| Title only, no tracks | 702 | 10% | Title (cold start) |
| Title + 25 random tracks | 684 | 10% | Many tracks, unordered |
| Title + first track | 682 | 10% | Title + one seed |

**The metric** is the harmonic mean of NDCG@50 and Recall@50, each averaged over playlists:
`Score = 2 · NDCG@50 · Recall@50 / (NDCG@50 + Recall@50)`.
Recall rewards finding hidden tracks anywhere in your 50; NDCG rewards putting them near the top. A harmonic mean punishes a weak side, so you need both: good candidates first (recall), then good ordering (NDCG). Scores are rounded to 3 decimals, and the final ranking uses the hidden part of the test set, not the public leaderboard.

## Winning strategy

Two stages: cheap generators pull a few hundred likely tracks per playlist (this sets the recall ceiling), then a LightGBM ranker orders them (lifts NDCG and Recall@50). Top teams in the RecSys Challenge 2018 used this shape.

*Diagram (original doc):* Seed tracks + playlist title → **Stage 1 · Candidate generators** (Co-occurrence kNN, EASE, ALS/BPR, Embedding kNN, Title model, Artist + popularity) → Candidate pool (union, ~300–500 tracks per playlist) → Feature builder (scores, ranks, popularity, artist match, cosines) → **Stage 2 · LightGBM LambdaRank** (trained on Val-A, checked on Val-B) → Top 50 + fallback fill (title-popular, then popular tracks) → CSV.

Each stage pays off on its own: a tuned blend of the generators is already a strong submission by hour 10, and the reranker is the upgrade on top. Rough order of value: faithful local validation, EASE + co-occurrence tuned per scenario, the reranker, then title embeddings and audio.

## 20-hour timeline

| Hours | Phase | Milestone |
| --- | --- | --- |
| 0–1 | Setup + data loading | |
| 1–2 | Exploration | |
| 2–3 | Validation split + metric | |
| 3–4 | Baselines + first CSV | **Submission at h4** |
| 4–10 | Candidate generators | **Submission at h10** |
| 10–15 | LightGBM reranker | **Submission at h15** |
| 15–18 | Final retrain + inference | **Final answer locked at h18** |
| 18–20 | Buffer + final checks | |

Submit at least at each milestone; between them, spend the hourly slot only on changes that already improved Val-B. If a phase overruns by more than an hour, cut scope (fewer generators, one reranker model) rather than pushing the final retrain past hour 18.

## Step-by-step workflow

1. **Setup and data loading.** Python env, download (`--include-audio`), map every `song_id` to a dense integer index once, store playlists as a sparse playlist×track CSR matrix, dequantise embeddings once (codes × scale) and L2-normalise.
2. **Exploration (30–60 min).** Number of playlists and unique tracks; playlist length distribution; how many tracks cover 90% of occurrences; share of test seed tracks seen in train; most common normalised titles; exact title column name.
3. **Local validation that mimics the test.** Hold out ~20,000 train playlists, cut each into a test-like scenario with the same mix; train models only on the rest. Split into Val-A (train/tune) and Val-B (measure). Check lengths are compatible with the scenario (a 25-random playlist needs > 25 tracks).
4. **Baselines and first submission (by hour 4).** Popularity; title → tracks (normalised title counts); co-occurrence / playlist-kNN (score tracks by overlap of their playlists with the seeds, with playlist-length and popularity damping). Blend and submit.
5. **Strong candidate generators (hours 4–10).**

   | Generator | How | Best for |
   | --- | --- | --- |
   | Co-occurrence kNN | tuned | Every scenario with seeds |
   | EASE | closed form on the top 20k–60k tracks; B = I − P/diag(P), P = (XᵀX + λI)⁻¹, λ ≈ 200–1000 | 5, 10, 25 seeds; usually the single best |
   | ALS / BPR | `implicit`, 128–256 factors | Diversity vs EASE |
   | Collaborative embedding kNN | mean of seed embeddings (later seeds weigh more in "first N") | 1–5 seeds, rare tracks |
   | Title models | exact title counts + sentence-transformer nearest titles | Title-only, title + 1 |
   | Artist affinity | popular tracks of seed artists | Seeded scenarios |
   | Audio kNN | as collaborative with audio vectors | Rare tracks |

   Measure candidate recall per generator and for the union: the reranker cannot recover a track that never enters the pool.
6. **LightGBM reranker (hours 10–15).** One row per candidate, label = hidden or not, LambdaRank with groups = playlists, NDCG@50 early stopping on Val-B. Features: generator scores and ranks, number of generators proposing the track, popularity, artist overlap, cosine to seed centroid / max / last seed, title–track frequency, scenario, number of seeds, playlist-level stats. Subsample negatives.
7. **Final training and inference (hours 15–18).** Refit generators on all training playlists, regenerate test candidates, rerank, top 50, fill gaps with title-popular then popular tracks.
8. **Write and check the submission.** 350,000 rows, every test playlist ID, 50 distinct non-seed tracks, all `track_id` in metadata.

## Per-scenario playbook

| Scenario | Weight | Primary generators | Tricks |
| --- | --- | --- | --- |
| Title + first 10 | 50% | EASE, co-occurrence kNN, ALS, title model | Small title weight; weight later seeds slightly more |
| First 10, no title | 10% | EASE, co-occurrence kNN, ALS | Artist affinity matters more |
| First 5, no title | 10% | Co-occurrence kNN, EASE, embedding kNN | Slightly more popularity smoothing; recency on last 2–3 seeds |
| Title + 25 random | 10% | EASE, co-occurrence kNN | Unordered: no recency weighting; least popularity smoothing |
| Title + first track | 10% | Title model, embedding kNN, co-occurrence, same-artist | Blend title and seed roughly equally |
| Title only | 10% | Exact title counts, sentence-embedding similar titles | Back off exact → fuzzy title → popularity |

Tune blend weights and generator parameters per scenario on validation, even before the reranker.

## Team split and pitfalls

- Person A: data pipeline, validation split, metric, submission writer (owns the local leaderboard).
- Person B: seed-based generators. Person C: title models, then reranker features and LightGBM.
- Agree early on one candidate format (playlist_id, track_idx, generator, score, rank).

**Pitfalls:** validation playlists inside the matrices used to score them (leakage); validation scenarios cut differently from the test; tuning on the public leaderboard; duplicates/seed tracks/fewer than 50 tracks in a playlist; IDs read as numbers; spending hours on a deep model before a working blend exists; not saving checkpoints after each stage.

**Final checklist:** best file archived with its local score; 350,000 rows / 7,000 playlists / 50 distinct non-seed tracks each; last upload at least 2 hours before the end; code and notebooks saved.
