# Which Model at Which Step — Plain-Language Guide

## At a glance

Two stages: first gather a few hundred songs that might fit a playlist, then sort them so the best 50 come first. Top three models per step, best first.

| Step | What it does | Model 1 (do first) | Model 2 | Model 3 | Already in prototype |
| --- | --- | --- | --- | --- | --- |
| 4a. Candidates from seed songs | Uses the visible songs to collect songs that might belong | RP3beta | Bigger EASE / SANSA | SASRec | Co-occurrence, EASE, item/user kNN, embedding search |
| 4b. Playlist title | Turns a title like "chill sunday" into songs | Multilingual text encoder | Title words inside EASE | Two-tower model | Exact title + title encoder (TF-IDF fallback) |
| 4c. Extra signals (features) | More clues for the sorter | Item2Vec | Song-to-seed similarity scores | Audio embeddings | Popularity, artist match, embedding similarity |
| 6. Sort the candidates | Learns which candidates are right | CatBoost (YetiRank) | Tuned LightGBM | Average of 2–3 sorters | LightGBM + CatBoost, rank-averaged |
| 7. Final training | Last points before submitting | K-fold ranker on all validation data | Bigger validation set | Several runs averaged | Refit on all training data |

Steps 1–3 (setup, data check, practice test) and step 8 (writing the file) use no models.

**Words:** *seed songs* = songs we can see; *candidates* = shortlist for one playlist; *model* = recipe that scores songs; *Val-B* = our practice test — a change is kept only if its score goes up.

## Step 4a — Finding candidate songs from the seed songs

This step sets the ceiling: a song that never makes the shortlist can never be recommended.

1. **RP3beta (≈1 h, CPU).** Random walks seed song → playlist → song, with a penalty for globally popular songs. No training; finds different songs than EASE. One setting (beta ≈ 0.5).
2. **Bigger EASE or SANSA (≈1–2 h).** EASE learns how much each song predicts each other song, but only on the top N songs. Raise `ease_top` with more memory, or use SANSA (`pip install sansa`) to cover millions of songs.
3. **SASRec (≈3–4 h, GPU).** Next-word-style model for songs: reads the first songs in order and predicts what comes next. 70% of test playlists show the *first* songs, so order carries information other models ignore.

Also: **ALS** (`implicit`) as a classic alternative to EASE.

## Step 4b — Using the playlist title

80% of test playlists have a title, 10% have only a title. Titles mix languages, slang, emoji, typos.

1. **Multilingual text encoder (≈1 h).** `paraphrase-multilingual-MiniLM-L12-v2` or `intfloat/multilingual-e5-small`: "son pour dormir" ≈ "sleep music". Encode training titles once, find nearest titles, pool their songs.
2. **Title words inside EASE / RP3beta (≈1 h).** Treat each title word as an extra pseudo-song column, so the model learns word↔song links jointly (used by top 2018 teams).
3. **Two-tower model (≈2–3 h, GPU).** Learn to place titles and songs on the same map; best for unseen titles. Only after 1 and 2.

## Step 4c — Extra signals for the sorter

1. **Item2Vec (≈1 h, CPU).** Word2Vec on playlists as sentences (gensim, window ≈ 20, size 64–128); cosine to seeds as features or as a generator.
2. **Song-to-seed similarity (≈1–2 h).** Max and mean link strength to the seeds from EASE, RP3beta, Item2Vec.
3. **Audio embeddings (≈1 h).** Audio cosine to seeds + "song is rare" flag, so the sorter knows when to trust sound.

## Steps 6–7 — Sorting the candidates and finishing

1. **CatBoost YetiRank (≈1–2 h).** `CatBoostRanker(loss_function="YetiRank")`, compare on Val-B.
2. **Tuned LightGBM (≈1–2 h).** Try `rank_xendcg`, 200–300 negatives per playlist, a short Optuna search.
3. **Average of 2–3 sorters (≈1 h).** Average ranks; optionally separate sorters for no / few / many seeds.

Final training: k-fold ranker over all validation playlists; bigger validation set (50,000+) if memory allows; 3–5 seeds averaged.

## Order of work and who does what

| Order | Add | Helps | Lead |
| --- | --- | --- | --- |
| 1 | RP3beta + bigger EASE | All seeded | Coder |
| 2 | Multilingual title encoder + title words in EASE | Titles, esp. title-only | Coder + teammate checking title examples |
| 3 | CatBoost averaged with LightGBM | Everything | Coder |
| 4 | Item2Vec + song-to-seed similarity | Everything | Coder |
| 5 | SASRec (GPU + 5 h left) | First 5 / first 10 | Coder |
| 6 | Audio, two-tower, k-fold sorter | Rare songs, unusual titles | If time remains |

Non-coding teammate: keep the score sheet; read 20 example predictions for nonsense; collect messy titles; watch the clock (stop building at hour 18); check each submission (350,000 rows, 50 songs per playlist, no repeats); prepare final slides.
