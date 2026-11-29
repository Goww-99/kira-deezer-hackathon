"""Tiny synthetic dataset with the exact schema of the real raw files (HANDOVER §2).

Structure that later generators can learn: tracks belong to genre clusters (via their artist), training
playlists draw mostly from one cluster with a popularity skew, and titles come from a per-cluster vocabulary.
Deliberate edge cases: numeric-looking string IDs, ``popularity_rank`` zeros, missing and all-zero embeddings,
emoji / Cyrillic titles, a test track absent from the metadata, all six test scenarios plus ``other`` rows,
and two training shards (readers must glob ``*``).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

N_TRACKS = 600
N_ARTISTS = 60
ALBUMS_PER_ARTIST = 2
N_CLUSTERS = 6
N_TRAIN = 800
N_TRAIN_SHARDS = 2
EMB_DIM = 16
AUDIO_DIM = 8
TEST_PER_SCENARIO = 6
UNKNOWN_TRACK_ID = "999999999"  # appears in the test input, not in the metadata

CLUSTER_TITLES = [
    ["chill", "Chill Vibes", "chill  vibes!!", "lofi chill"],
    ["workout", "Workout 💪", "gym", "running"],
    ["rap fr", "Rap FR", "rap français", "rap"],
    ["été 2023", "summer", "Été 2023 ☀️", "summer hits"],
    ["музыка", "Музыка", "русская музыка", "rock"],
    ["🔥", "🔥🔥", "party", "Party 🔥"],
]

# (n_seeds, has_title, random_positions) per test scenario, in HANDOVER order
TEST_SCENARIOS = {
    "title_only": (0, True, False),
    "title_1": (1, True, False),
    "first5": (5, False, False),
    "first10": (10, False, False),
    "title_10": (10, True, False),
    "title_25rand": (25, True, True),
}

TRAIN_SCHEMA = pa.schema(
    [
        ("playlist_id", pa.string()),
        ("title", pa.string()),
        ("nb_tracks", pa.int64()),
        ("nb_distinct_artists", pa.int64()),
        ("nb_distinct_albums", pa.int64()),
        ("nb_favorites", pa.int64()),
        ("tracks", pa.list_(pa.string())),
    ]
)
TEST_SCHEMA = pa.schema(
    [("playlist_id", pa.string()), ("title", pa.string()), ("tracks", pa.list_(pa.string()))]
)
META_SCHEMA = pa.schema(
    [
        ("song_id", pa.string()),
        ("album_id", pa.string()),
        ("artist_id", pa.string()),
        ("lyrics_id", pa.string()),
        ("song_title", pa.string()),
        ("album_title", pa.string()),
        ("artist_name", pa.string()),
        ("lyrics_extract", pa.string()),
        ("popularity_rank", pa.int64()),
        ("collaborative_embedding", pa.list_(pa.int8())),
        ("collaborative_embedding_scale", pa.float32()),
    ]
)
AUDIO_SCHEMA = pa.schema(
    [
        ("song_id", pa.string()),
        ("audio_embedding", pa.list_(pa.int8())),
        ("audio_embedding_scale", pa.float32()),
    ]
)


@dataclass(frozen=True)
class SyntheticDataset:
    """Paths and ground truth of a written synthetic dataset."""

    raw_dir: Path
    song_ids: list[str]
    track_cluster: np.ndarray
    test_scenarios: dict[str, str]  # playlist_id -> expected scenario key ("other" for controls)


def quantise(vectors: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Organisers' scheme: scale = max|x| / 127, codes = round(x / scale); zero vector -> scale 0."""
    scale = np.abs(vectors).max(axis=1) / 127.0
    safe = np.where(scale > 0, scale, 1.0)
    codes = np.clip(np.rint(vectors / safe[:, None]), -127, 127).astype(np.int8)
    return codes, scale.astype(np.float32)


def write_synthetic_dataset(raw_dir: Path, seed: int = 0) -> SyntheticDataset:
    """Write train (2 shards), test input, metadata and audio parquet files under ``raw_dir``."""
    rng = np.random.default_rng(seed)
    song_ids = [str(100_000 + 7 * i) for i in range(N_TRACKS)]
    artist_of = rng.integers(0, N_ARTISTS, N_TRACKS)
    cluster_of = artist_of % N_CLUSTERS
    weight = 1.0 / (1.0 + rng.permutation(N_TRACKS)) ** 0.8  # popularity skew

    _write_metadata(raw_dir, rng, song_ids, artist_of, cluster_of, weight)
    _write_audio(raw_dir, rng, song_ids, cluster_of)
    _write_train(raw_dir, rng, song_ids, artist_of, cluster_of, weight)
    expected = _write_test(raw_dir, rng, song_ids, cluster_of, weight)
    return SyntheticDataset(raw_dir, song_ids, cluster_of, expected)


def _cluster_vectors(rng: np.random.Generator, cluster_of: np.ndarray, dim: int) -> np.ndarray:
    centroids = rng.normal(size=(N_CLUSTERS, dim))
    return centroids[cluster_of] + 0.5 * rng.normal(size=(len(cluster_of), dim))


def _write_metadata(raw_dir, rng, song_ids, artist_of, cluster_of, weight) -> None:
    n = len(song_ids)
    album_of = artist_of * ALBUMS_PER_ARTIST + rng.integers(0, ALBUMS_PER_ARTIST, n)
    order = np.argsort(weight)  # least popular first
    pop_rank = np.empty(n, np.int64)
    pop_rank[order] = np.linspace(1, 1_000_000, n).astype(np.int64)  # 1 = least ... 1e6 = most popular
    pop_rank[rng.random(n) < 0.1] = 0  # unranked
    codes, scale = quantise(_cluster_vectors(rng, cluster_of, EMB_DIM))
    emb: list[list[int] | None] = [c.tolist() for c in codes]
    scales: list[float | None] = scale.tolist()
    for i in rng.choice(n, n // 20, replace=False):  # missing embeddings
        emb[i], scales[i] = None, None
    emb[1], scales[1] = [0] * EMB_DIM, 0.0  # all-zero vector => scale 0
    has_lyrics = rng.random(n) < 0.6
    table = pa.table(
        {
            "song_id": song_ids,
            "album_id": [f"{9_000 + a}" for a in album_of],
            "artist_id": [f"{5_000 + a}" for a in artist_of],
            "lyrics_id": [f"{70_000 + i}" if h else None for i, h in enumerate(has_lyrics)],
            "song_title": [f"Song {i}" for i in range(n)],
            "album_title": [f"Album {a}" for a in album_of],
            "artist_name": [f"Artist {a}" for a in artist_of],
            "lyrics_extract": [f"la la la {i}" if h else None for i, h in enumerate(has_lyrics)],
            "popularity_rank": pop_rank,
            "collaborative_embedding": emb,
            "collaborative_embedding_scale": scales,
        },
        schema=META_SCHEMA,
    )
    _write(table, raw_dir / "tracks" / "tracks_metadata-000000000000.parquet")


def _write_audio(raw_dir, rng, song_ids, cluster_of) -> None:
    keep = rng.random(len(song_ids)) < 0.9  # audio covers only part of the catalogue
    codes, scale = quantise(_cluster_vectors(rng, cluster_of, AUDIO_DIM))
    idx = np.flatnonzero(keep)
    table = pa.table(
        {
            "song_id": [song_ids[i] for i in idx],
            "audio_embedding": [codes[i].tolist() for i in idx],
            "audio_embedding_scale": scale[idx],
        },
        schema=AUDIO_SCHEMA,
    )
    _write(table, raw_dir / "embeddings-audio" / "tracks_audio_embeddings-000000000000.parquet")


def _sample_playlist(rng, cluster: int, length: int, cluster_of, weight) -> np.ndarray:
    in_cluster = rng.random(length) < 0.85
    pool_in = np.flatnonzero(cluster_of == cluster)
    p_in = weight[pool_in] / weight[pool_in].sum()
    p_all = weight / weight.sum()
    picks = np.where(
        in_cluster,
        rng.choice(pool_in, length, p=p_in),
        rng.choice(len(weight), length, p=p_all),
    )
    return np.array(list(dict.fromkeys(picks.tolist())))  # distinct, order kept


def _write_train(raw_dir, rng, song_ids, artist_of, cluster_of, weight) -> None:
    rows = []
    for i in range(N_TRAIN):
        cluster = int(rng.integers(N_CLUSTERS))
        tracks = _sample_playlist(rng, cluster, int(rng.integers(8, 61)), cluster_of, weight)
        title = None if i % 97 == 0 else str(rng.choice(CLUSTER_TITLES[cluster]))
        rows.append(
            {
                "playlist_id": str(40_000_000 + i),
                "title": title,
                "nb_tracks": len(tracks),
                "nb_distinct_artists": len(set(artist_of[tracks].tolist())),
                "nb_distinct_albums": len(tracks),  # approximate; train-only, never a feature
                "nb_favorites": int(rng.poisson(3)),
                "tracks": [song_ids[t] for t in tracks],
            }
        )
    for shard in range(N_TRAIN_SHARDS):
        part = rows[shard::N_TRAIN_SHARDS]
        _write(
            pa.Table.from_pylist(part, schema=TRAIN_SCHEMA),
            raw_dir / "playlists" / "train" / f"playlists_train-{shard:012d}.parquet",
        )


def _write_test(raw_dir, rng, song_ids, cluster_of, weight) -> dict[str, str]:
    rows, expected = [], {}
    pid = 70_000_000
    for scenario, (k, has_title, random_pos) in TEST_SCENARIOS.items():
        for _ in range(TEST_PER_SCENARIO):
            cluster = int(rng.integers(N_CLUSTERS))
            full = _sample_playlist(rng, cluster, 60, cluster_of, weight)
            pos = np.sort(rng.choice(len(full), k, replace=False)) if random_pos else np.arange(k)
            title = str(rng.choice(CLUSTER_TITLES[cluster])) if has_title else None
            rows.append({"playlist_id": str(pid), "title": title, "tracks": [song_ids[t] for t in full[pos]]})
            expected[str(pid)] = scenario
            pid += 1
    # control-style playlists with unexpected clue combinations, and a track missing from metadata
    controls = [
        ("control 3", [song_ids[0], song_ids[1], UNKNOWN_TRACK_ID]),
        (None, []),
        ("control 7", song_ids[10:17]),
    ]
    for title, tracks in controls:
        rows.append({"playlist_id": str(pid), "title": title, "tracks": tracks})
        expected[str(pid)] = "other"
        pid += 1
    _write(
        pa.Table.from_pylist(rows, schema=TEST_SCHEMA),
        raw_dir / "playlists" / "test-input" / "playlists_test_input-000000000000.parquet",
    )
    return expected


def _write(table: pa.Table, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(table, path)
