# Hackathon Unaite × Deezer — Track 2 (Data Challenge) Rules & Reference

**Event:** Hackathon Unaite × Deezer — *Personalize Your Experience*  
**Dates:** Saturday, November 28 – Sunday, November 29, 2026 (Deezer, Paris)  
**Track:** Track 2 · ML / Data Challenge — *Data Catalogue (Playlist Continuation)*  
**Official Challenge Info:** <https://hackdeezer.unaite.fr/info>

---

## 1. Key Deadlines & Submission Cadence

- **Final Submission Deadline:** **Sunday, November 29, 2026 at 12:00 PM (noon)**, before the pitches.
- **Submission Frequency:** Maximum **1 submission per hour**.
- **What You Submit:** **Only a `.csv` file** containing your predictions (you do **not** submit model code, weights, or Parquet files on the leaderboard platform).
- **Leaderboard Split:**
  - The live hourly leaderboard scores your CSV on a **restricted public subset** of the 7,000 test playlists to prevent overfitting.
  - The **final ranking** is computed at the end of the event on the **remaining private subset** of the test playlists.
  - Scores on the leaderboard are rounded to **3 decimal places** (ties are shared).

---

## 2. Required Submission CSV Format

- **File Type:** UTF-8, comma-separated (`,`) `.csv`
- **Header:** `playlist_id,rank,track_id`
- **Row Count:** **350,000 prediction rows** (+ 1 header row = 350,001 lines)
  - Exactly **50 predictions** for each of the **7,000** playlists in `playlists_test_input-000000000000.parquet`.
- **Columns:**
  - `playlist_id`: Exact `playlist_id` string from `playlists_test_input-000000000000.parquet`.
  - `rank`: Integer from `1` to `50` (`1` = highest confidence).
  - `track_id`: Deezer `song_id` string from `tracks_metadata-*.parquet`.
- **Strict Constraints:**
  1. **50 distinct tracks** per playlist (no duplicates within a playlist).
  2. **Exclude seed tracks:** Do **not** include any track already present in that playlist's `tracks` list in `playlists_test_input`.
  3. **Preserve string IDs:** Keep anonymized IDs (`playlist_id`, `song_id`) as strings.
- **Provenance Controls (`test_controls`):**
  - `playlists_test_input-controls-v1.parquet` contains 128 provenance control playlists.
  - Predictions for these 128 control playlists are **optional** and **excluded from scoring** (CSVs with only the 7,000 test playlists are accepted).

### Example CSV
```csv
playlist_id,rank,track_id
a8fc2632-984e-41ec-8c49-2cf21afee630,1,0000738c-06f2-4469-8b38-bc55a09cd73c
a8fc2632-984e-41ec-8c49-2cf21afee630,2,1496cd2c-8235-4448-88ec-43cae0e93124
...
a8fc2632-984e-41ec-8c49-2cf21afee630,50,9cd203dd-2a57-4369-b4cf-9212ce2a27e2
```

---

## 3. Evaluation Metric

Submissions are scored using the **Harmonic Mean of $\text{NDCG@50}$ and $\text{Recall@50}$** averaged over the evaluated playlists (if either metric is `0`, the total score is `0`):

$$\mathrm{Score} = \frac{2 \cdot \mathrm{NDCG@50} \cdot \mathrm{Recall@50}}{\mathrm{NDCG@50} + \mathrm{Recall@50}}$$

For a playlist $p$ with hidden ground-truth tracks $T_p$, let $r_{p,i} = 1$ if the predicted track at rank $i \in \{1,\dots,50\}$ belongs to $T_p$, and $0$ otherwise:

- **$\text{NDCG@50}$** (rewards placing relevant tracks at the very top of the 50 predictions):
  $$\mathrm{DCG@50}_p = \sum_{i=1}^{50} \frac{r_{p,i}}{\log_2(i + 1)}, \qquad \mathrm{IDCG@50}_p = \sum_{i=1}^{\min(50, |T_p|)} \frac{1}{\log_2(i + 1)}, \qquad \mathrm{NDCG@50}_p = \frac{\mathrm{DCG@50}_p}{\mathrm{IDCG@50}_p}$$

- **$\text{Recall@50}$** (fraction of hidden ground-truth tracks recovered anywhere in the top 50):
  $$\mathrm{Recall@50}_p = \frac{\sum_{i=1}^{50} r_{p,i}}{|T_p|}$$

---

## 4. Test Set Scenarios (7,000 Playlists)

| Scenario | Seed Tracks | Title Provided? | Count | Share |
|---|---:|:---:|---:|---:|
| Cold-start (Title only) | 0 | Yes | 702 | 10.03% |
| Title + 1st track | 1 (first) | Yes | 682 | 9.74% |
| 5 tracks, no title | 5 (first) | No | 710 | 10.14% |
| 10 tracks, no title | 10 (first) | No | 722 | 10.31% |
| Title + 10 first tracks | 10 (first) | Yes | 3,500 | 50.00% |
| Title + 25 random tracks | 25 (random) | Yes | 684 | 9.77% |
| **Total** | — | — | **7,000** | **100.00%** |

---

## 5. Dataset Overview & Technical Notes

All Parquet files are located in `dataset/` (4.46 GB total; excluded from Git via `.gitignore`):

1. **`playlists/train/playlists_train-part-*.parquet`** (7 files, **1,000,000** playlists, **66,935,312** track occurrences, **8,306,919** unique tracks):
   - Columns: `playlist_id`, `title`, `nb_distinct_albums`, `nb_distinct_artists`, `nb_tracks` (5–250), `nb_favorites`, `tracks` (ordered `list<string>` of `song_id`).
2. **`playlists/test-input/playlists_test_input-000000000000.parquet`** (1 file, **7,000** playlists):
   - Columns: `playlist_id`, `title`, `tracks`.
3. **`tracks/tracks_metadata-part-*.parquet`** (6 files, **8,249,131** tracks):
   - Columns: `song_id`, `album_id`, `artist_id`, `album_title`, `artist_name`, `song_title`, `lyrics_id` (75.84% null), `lyrics_extract` (75.84% null, max 500 chars), `popularity_rank` (`1` = least popular, `1,000,000` = most popular, `0` = unranked), `collaborative_embedding` (`128`-dim `int8`), `collaborative_embedding_scale` (`float32`).
   - **Dequantizing embeddings:** `vector = np.asarray(collaborative_embedding, dtype=np.float32) * np.float32(collaborative_embedding_scale)`.
4. **Optional Audio Embeddings** (not downloaded by default; pass `--include-audio` to `download-datasets.py` if needed):
   - `embeddings-audio/tracks_audio_embeddings-*.parquet` (`song_id`, `audio_embedding`, `audio_embedding_scale`).
5. **Data Privacy & Anonymization:**
   - All IDs are anonymized; no personal user data and no raw audio files are included.

---

## 6. Local Workspace & Git Rules

- **Do not commit `dataset/` or `files.zip`:** Both are ignored in `.gitignore` (4.46 GB exceeds GitHub limits).
- **Analysis & Reference Files:**
  - Exploratory notebook: `0_dataset_analysis.ipynb`
  - Visual EDA & submission PDF: `Deezer_Dataset_Analysis_and_Submission_Guide.pdf`
  - Branch: `Trisha` on `https://github.com/Goww-99/kira-deezer-hackathon`
