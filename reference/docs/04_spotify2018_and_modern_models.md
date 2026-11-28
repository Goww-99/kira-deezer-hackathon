# Spotify RecSys Challenge 2018 — Winners' Approaches and What We Can Reuse

## How close is it to our challenge?

Very close: same task, and **all six of our test scenarios also existed in 2018**. Differences: 50 vs 500 songs, our metric, Deezer's provided embeddings, 20 hours vs several months.

| Aspect | Spotify RecSys 2018 | Our Deezer challenge | Meaning for us |
| --- | --- | --- | --- |
| Task | Continue a playlist | Same | Methods transfer directly |
| Training data | 1M playlists, 2.26M tracks, 66 tracks/playlist avg | Deezer playlists | Same sparse-matrix tricks |
| Test set | 10,000 playlists, 10 scenarios × 1,000 | 7,000, 6 scenarios, half title + first 10 | We can weight effort |
| Predictions | 500 | 50 | Top-of-list ranking matters more |
| Metric | R-precision, NDCG@500, clicks (Borda) | Harmonic mean NDCG@50 / Recall@50 | Scores not comparable |
| Song info | Names only (no audio in main track) | Artist/album IDs, popularity, collaborative + audio embeddings | We start with MF-like vectors for free |
| Leaderboard | Public on 50% of test | Public on part of test | Trust local validation |

Source: Zamani et al., *An Analysis of Approaches Taken in the ACM RecSys Challenge 2018* (arXiv:1810.01520).

## Top teams (main track)

113 teams, 1,228 runs; **vl6 (Layer 6 AI)** won both tracks.

| Rank | Team | R-prec | NDCG@500 | Core approach |
| --- | --- | --- | --- | --- |
| 1 | vl6 | 0.2241 | 0.3946 | Two-stage: WRMF candidates, XGBoost reranker with CNN and kNN features |
| 2 | hello world! | 0.2234 | 0.3932 | Autoencoder over tracks + artists, char-CNN on titles |
| 3 | Avito | 0.2153 | 0.3846 | Two-stage: LightFM (WARP) on tracks and titles, XGBoost reranker |
| 4 | Creamy Fireflies | 0.2202 | 0.3857 | Ensemble of popularity, kNN, content filters, tuned per scenario |
| 6 | HAIR | 0.2163 | 0.3803 | Neighbour CF + reweighting/reranking |
| 7 | KAENEN | 0.2091 | 0.3747 | Item/playlist kNN with IDF weighting, ALS, title matching |

**Organisers' findings:** titles were badly used by everyone (adding a title often hurt); one seed song helps a lot (title + first track ≫ title only); random seeds beat first seeds; methods converge with few seeds and diverge with many; audio features barely helped; common ingredients were two-stage retrieval + reranking, MF, IDF-damped neighbours, tree-based learning to rank.

## The winner: vl6

*Diagram (original doc):* playlist with songs → **WRMF retrieval** (20,000 candidates, >90% recall) → extra scorers on candidates (CNN over song order; item-item kNN β = 0.9; user-user kNN β = 0.6; blend) → feature extraction (playlist, song, playlist–song + the 5 scores) → **XGBoost pairwise ranking** (150 trees, depth 10, 20 + 20 samples per playlist) → final list. Title-only playlists go through a separate **name-SVD** cold-start model.

- **WRMF:** 200 factors, α = 100, λ = 0.001; top 1,000 already held ~60% recall.
- **CNN:** gated convolutions over the sequence; trained to predict songs *anywhere later*, not just the next.
- **kNN with popularity damping:** score × popularity^−(1−β); damping helped significantly.
- **Blend:** standardised scores, 0.1 WRMF + 0.4 CNN + 0.3 user-user + 0.3 item-item, weights from a small grid.
- Validation NDCG: kNN models 0.355 / 0.353, blend 0.373, reranker 0.385.
- **Reranker features:** the 5 scores; playlist features (length, avg popularity, homogeneity); song features (artist, album, consistency of its playlists); **playlist–song features** (artist/album overlap, latent similarity to seeds) — the biggest gain.
- **Cold start:** truncated SVD on (playlists + songs) × names; NDCG 0.208 vs 0.082 for popularity.
- **Validation set-up:** 9,000 playlists with the test's length distribution, cut like the test; separate 90,000-playlist split to train the reranker.

## Other teams

| Team | Candidates | Titles | Combining | Lesson |
| --- | --- | --- | --- | --- |
| hello world! | Autoencoder rebuilding tracks + artists ("hide-and-seek" training) | Char-CNN | Linear mix, more title weight for short playlists | Title weight should depend on seed count |
| Avito | LightFM WARP | Second LightFM on titles | Union reranked by XGBoost | Titles as their own candidate source |
| Creamy Fireflies | Popularity, track-kNN, playlist-kNN, artist/album content | Stemmed titles | Weights tuned per scenario; boost songs similar to last seeds | Tuned blend without a ranker reached 4th |
| KAENEN | Item/playlist kNN with IDF, ALS | Stemmed string matching + ALS on names | Switching/weighting hybrid | Simple fast methods are competitive |

## What we copy, step by step

| Priority | Our step | Technique | What we change |
| --- | --- | --- | --- |
| 1 | Validation | Test-like length distribution, separate split for the ranker | Match lengths per scenario; keep ranker training separate from generator fitting |
| 2 | Candidates | Item/user kNN with popularity damping (β 0.9 / 0.6) | Add both; tune β |
| 3 | Titles | Name SVD | Title generator for title-only and title + 1 |
| 4 | Ranker | Playlist–song features + homogeneity | Add artist/album overlap, latent similarity, homogeneity |
| 5 | Blend | z-score + greedy small-grid weights per scenario | Replace rank fusion; use blend as ranker feature |
| 6 | Candidates | MF retrieval | Deezer collaborative embeddings play this role; add ALS if recall is low |
| 7 | Order | Boost songs similar to last seeds; sequence model | Cheap recency weighting first, sequence model later |
| 8 | Ranker | Pairwise loss, ~20+20 samples, deeper trees | Try in LightGBM |
| 9 | Titles | More title weight with fewer seeds | n_seeds feature + per-scenario blend weights |

## What not to copy

Candidate pool of 20,000 (we need ~300–1,000 for 50 outputs); their metric; scenarios we don't have (100-song playlists, title + first 25); the CNN and adversarial autoencoders unless time remains; building audio features. Our advantage: ready-made collaborative and audio embeddings. Titles remain an open opportunity — test every title feature separately on title scenarios.

## 2018 vs today: modern models for the same architecture

| Part | vl6 in 2018 | Best modern option | Why |
| --- | --- | --- | --- |
| Main candidate model | WRMF | EASE, or SANSA for millions of songs | Shallow linear autoencoders match deep models; SANSA scales EASE |
| Neighbour models | Item/user kNN | Same, popularity-damped | Still strong baselines (Deezer's 2023 benchmark included session-kNN) |
| Song order | Gated CNN | SASRec with full/sampled softmax CE, gSASRec; Deezer MF-Transformer | Transformers standard for sequences; SASRec-CE beats BERT4Rec |
| Song vectors | Learned (WRMF) | Deezer embeddings, used to initialise neural models | Deezer initialises from MF before training its Transformer |
| Titles | Name SVD | Multilingual sentence encoder (optionally fine-tuned, beeFormer idea) | Understands meaning and languages |
| Reranker | XGBoost pairwise | LightGBM LambdaRank + CatBoost YetiRank, averaged | GBDTs remain strongest for tabular ranking |
| Audio | Spotify descriptors | Deezer audio embeddings as features for rare songs | Modest help, long tail |

*Diagram (original doc):* same two stages; Stage 1 generators = **EASE/SANSA**, **Transformer (SASRec or MF-Transformer)**, **title encoder** (new since 2018) + popularity-damped kNN, Deezer embeddings kNN, artist + popularity → candidate pool (~500) → features → LightGBM + CatBoost rankers (rank-averaged) → top 50.

## Recent research (numbers not comparable across papers)

| Year | Work | Key result |
| --- | --- | --- |
| 2024 | beeFormer (RecSys) | Fine-tune sentence transformers on interaction data |
| 2023 | Deezer, *A Scalable Framework for APC* (SIGIR) | Represent-then-aggregate; MF-initialised song vectors + Transformer; deployed on Deezer in 2022; session-kNN baseline R-prec 21.4%, NDCG 27.7% on their split |
| 2023 | Deezer, *Track Mix with Transformers* (RecSys) | Decoder-only Transformer on millions of Deezer playlist sequences |
| 2023 | SANSA (RecSys) | EASE on millions of items, sparse, low memory |
| 2023 | SASRec vs BERT4Rec (RecSys) | SASRec with cross-entropy beats BERT4Rec, trains faster |
| 2023 | gSASRec (RecSys) | +9.47% NDCG over BERT4Rec on ML-1M, 73% less training time, >1M items |
| 2018 | vl6 | R-prec 0.2241, NDCG@500 0.3946 — still the reference on the original test |

## Best stack for us and expected gains

| Level | Ready by | Adds | Evidence |
| --- | --- | --- | --- |
| 1 Baseline | Hour 4 | Popularity, title matching, co-occurrence | First leaderboard score |
| 2 Modern ensemble | Hour 10 | EASE/SANSA, damped kNN, embedding kNN, multilingual titles, z-score blend | vl6 blend +0.018 NDCG@500 over best single model |
| 3 Learned ranker | Hour 15 | LightGBM + CatBoost, playlist–song + homogeneity features | vl6 ranker +0.012 NDCG@500 over blend |
| 4 Sequence model | Hour 18 if GPU | SASRec / gSASRec / MF-Transformer | vl6 order model got the largest blend weight |

One model per scenario if forced: EASE (or SANSA) for seeded playlists, multilingual title encoder for title-only.
Sanity checks (vl6 per-scenario NDCG): title-only 0.204 ≈ half of 5–10 seeds (0.37–0.40); title + 1 song 0.309; title + 25 random 0.56.

## Sources

- Zamani, Schedl, Lamere, Chen — arXiv:1810.01520
- Volkovs et al. — *Two-stage Model for Automatic Playlist Continuation at Scale* (cs.toronto.edu/~mvolkovs/recsys2018_challenge.pdf); code: github.com/layer6ai-labs/vl6_recsys2018
- Bendada et al. — arXiv:2304.09061 (code github.com/deezer/APC-RTA); arXiv:2307.03045
- Spišák et al. — SANSA (pypi.org/project/sansa)
- Klenitskiy & Vasilev — arXiv:2309.07602; Petrov & Macdonald — gSASRec, arXiv:2308.07192; Vančura et al. — beeFormer, arXiv:2409.10309
