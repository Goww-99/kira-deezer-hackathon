"""Shared helpers used by all four notebooks.

Everything that must be identical across notebooks lives here:
configuration, data loading, the validation split, the metric and
the submission writer. Change things here once, not in each notebook.
"""
from __future__ import annotations

import json
import pickle
import re
import time
import unicodedata
from dataclasses import dataclass, asdict
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd


# --------------------------------------------------------------------------- #
# Configuration
# --------------------------------------------------------------------------- #
@dataclass
class Config:
    # paths
    data_dir: str = "dataset"           # folder created by download-datasets.py
    cache_dir: str = "cache"            # intermediate files shared between notebooks
    out_dir: str = "submissions"        # submission CSVs
    title_col: str = "title"            # name of the playlist-title column (check schema)

    # size of the run
    quick: bool = True                  # True = small sample for fast iteration
    seed: int = 42
    n_val: int = 20_000                 # held-out playlists (half Val-A, half Val-B)
    quick_n_val: int = 4_000
    train_sample: int | None = None     # cap on training playlists (None = all)
    quick_train_sample: int = 200_000

    # candidate generation
    n_cand: int = 150                   # candidates kept per generator per playlist
    n_pop_cand: int = 50                # popular tracks always added to the pool

    # co-occurrence / kNN
    cooc_a: float = 0.5                 # playlist-length damping
    cooc_b: float = 2.0                 # reward for playlists sharing many seeds
    cooc_c: float = 0.3                 # popularity damping
    item_knn_beta: float = 0.9          # vl6: item-item kNN, score * pop^-(1-beta)
    user_knn_beta: float = 0.6          # vl6: user-user kNN
    knn_max_rows: int = 50_000          # cap on neighbour playlists per query

    # EASE / SANSA
    ease_top: int = 20_000              # most popular tracks kept for EASE (GPU: 40k-60k)
    quick_ease_top: int = 5_000
    ease_lambda: float = 500.0
    use_sansa: bool = False             # True = SANSA on all tracks (pip install sansa)

    # embeddings
    emb_top: int = 300_000              # tracks searchable by embedding kNN
    use_audio: bool = True              # use audio embeddings if downloaded

    # titles
    title_model: str | None = "paraphrase-multilingual-MiniLM-L12-v2"  # None = TF-IDF fallback
    title_k: int = 30                   # similar training titles pooled per query
    title_min_sim: float = 0.35

    # ranker
    max_neg: int = 150                  # negatives per playlist for ranker training

    @property
    def nval(self) -> int:
        return self.quick_n_val if self.quick else self.n_val

    @property
    def ntrain(self) -> int | None:
        return self.quick_train_sample if self.quick else self.train_sample

    @property
    def ease_items(self) -> int:
        return self.quick_ease_top if self.quick else self.ease_top

    @property
    def tag(self) -> str:
        return "quick" if self.quick else "full"

    def paths(self):
        d = Path(self.data_dir)
        return {
            "train": f"{d}/playlists/train/playlists_train-*.parquet",
            "test": f"{d}/playlists/test-input/playlists_test_input-*.parquet",
            "meta": f"{d}/tracks/tracks_metadata-*.parquet",
            "audio": f"{d}/embeddings-audio/tracks_audio_embeddings-*.parquet",
        }

    def cache(self, name: str) -> Path:
        p = Path(self.cache_dir) / self.tag
        p.mkdir(parents=True, exist_ok=True)
        return p / name

    def out(self, name: str) -> Path:
        p = Path(self.out_dir)
        p.mkdir(parents=True, exist_ok=True)
        return p / name


def log(msg: str):
    print(time.strftime("%H:%M:%S"), msg, flush=True)


# --------------------------------------------------------------------------- #
# Text helpers
# --------------------------------------------------------------------------- #
def norm_title(t) -> str:
    """Lowercase, strip accents/emoji/punctuation, collapse spaces."""
    if not isinstance(t, str):          # None / NaN / pd.NA
        return ""
    t = unicodedata.normalize("NFKD", t.lower())
    t = "".join(c for c in t if not unicodedata.combining(c))
    t = re.sub(r"[^a-z0-9 ]+", " ", t)
    return re.sub(r"\s+", " ", t).strip()


def scenario_of(has_title: bool, n_seeds: int) -> str:
    """Map a test playlist to one of the six scenarios."""
    if n_seeds == 0:
        return "title_only"
    if n_seeds == 1:
        return "title_1"
    if n_seeds == 5:
        return "first5"
    if n_seeds == 10:
        return "title_10" if has_title else "first10"
    if n_seeds == 25:
        return "title_25rand"
    return f"other_{n_seeds}"


SCENARIOS = [  # name, n_seeds, has_title, random_seeds, count in the test set
    ("title_only", 0, True, False, 702),
    ("title_1", 1, True, False, 682),
    ("first5", 5, False, False, 710),
    ("first10", 10, False, False, 722),
    ("title_10", 10, True, False, 3500),
    ("title_25rand", 25, True, True, 684),
]


# --------------------------------------------------------------------------- #
# Data
# --------------------------------------------------------------------------- #
@dataclass
class Data:
    train: pd.DataFrame          # playlist_id, title_n, items (list of int)
    test: pd.DataFrame           # playlist_id, title_n, seeds (list of int), scenario
    song_ids: np.ndarray         # int index -> song_id string
    artist: np.ndarray           # int index -> artist code
    pop_rank_meta: np.ndarray    # popularity_rank from metadata (lower = more popular)
    emb: np.ndarray              # L2-normalised collaborative embeddings
    has_emb: np.ndarray
    aud: np.ndarray | None       # L2-normalised audio embeddings (optional)
    has_aud: np.ndarray | None

    @property
    def n_items(self) -> int:
        return len(self.song_ids)


def _dequantise(codes_col, scale_col, n):
    """codes x scale -> float32 matrix, L2-normalised; zero rows where missing."""
    is_vec = lambda e: isinstance(e, (list, tuple, np.ndarray))
    dim = next((len(e) for e in codes_col if is_vec(e)), 0)
    M = np.zeros((n, dim), np.float32)
    for i, (e, s) in enumerate(zip(codes_col, scale_col)):
        if is_vec(e) and not pd.isna(s):
            M[i] = np.asarray(e, np.float32) * np.float32(s)
    norms = np.linalg.norm(M, axis=1, keepdims=True)
    has = norms[:, 0] > 0
    M /= norms + 1e-8
    return M, has


def load_data(cfg: Config, use_cache: bool = True) -> Data:
    """Load train, test and track data; map song_id strings to integer indices."""
    cache = cfg.cache("data.pkl")
    if use_cache and cache.exists():
        log(f"loading cached data from {cache}")
        with open(cache, "rb") as f:
            return pickle.load(f)

    P = cfg.paths()
    log("reading parquet files")
    q = lambda pat: f"""
        SELECT CAST(playlist_id AS VARCHAR) AS playlist_id,
               {cfg.title_col} AS title,
               CAST(tracks AS VARCHAR[]) AS tracks
        FROM read_parquet('{pat}')"""
    train = duckdb.sql(q(P["train"])).df()
    test = duckdb.sql(q(P["test"]) + " WHERE playlist_id IS NOT NULL").df()
    meta = duckdb.sql(f"""
        SELECT CAST(song_id AS VARCHAR) AS song_id, artist_name, popularity_rank,
               collaborative_embedding AS emb, collaborative_embedding_scale AS emb_scale
        FROM read_parquet('{P["meta"]}')""").df()
    if cfg.ntrain and len(train) > cfg.ntrain:
        train = train.sample(cfg.ntrain, random_state=cfg.seed).reset_index(drop=True)

    song_ids = meta["song_id"].to_numpy()
    tid2idx = {s: i for i, s in enumerate(song_ids)}

    def to_idx(lst):
        if not isinstance(lst, (list, tuple, np.ndarray)):
            return []
        return list(dict.fromkeys(tid2idx[t] for t in lst if t in tid2idx))

    train = pd.DataFrame({
        "playlist_id": train["playlist_id"].to_numpy(),
        "title_n": [norm_title(t) for t in train["title"]],
        "items": [to_idx(l) for l in train["tracks"]],
    })
    train = train[train["items"].map(len) >= 2].reset_index(drop=True)

    test = pd.DataFrame({
        "playlist_id": test["playlist_id"].to_numpy(),
        "title_n": [norm_title(t) for t in test["title"]],
        "seeds": [to_idx(l) for l in test["tracks"]],
    })
    test["scenario"] = [scenario_of(bool(t), len(s)) for t, s in zip(test["title_n"], test["seeds"])]

    artist = pd.factorize(meta["artist_name"].fillna("?"))[0].astype(np.int32)
    pop_rank = meta["popularity_rank"].astype("float64")
    pop_rank = pop_rank.fillna(pop_rank.max()).to_numpy(np.float32)

    log("dequantising collaborative embeddings")
    emb, has_emb = _dequantise(meta["emb"].tolist(), meta["emb_scale"].tolist(), len(meta))

    aud = has_aud = None
    if cfg.use_audio and list(Path(cfg.data_dir).glob("embeddings-audio/*.parquet")):
        log("reading audio embeddings")
        a = duckdb.sql(f"""
            SELECT CAST(song_id AS VARCHAR) AS song_id, audio_embedding AS e, audio_embedding_scale AS s
            FROM read_parquet('{P["audio"]}')""").df()
        idx = a["song_id"].map(tid2idx)
        a = a[idx.notna()]
        idx = idx[idx.notna()].astype(int).to_numpy()
        M, h = _dequantise(a["e"].tolist(), a["s"].tolist(), len(a))
        aud = np.zeros((len(song_ids), M.shape[1]), np.float32)
        has_aud = np.zeros(len(song_ids), bool)
        aud[idx], has_aud[idx] = M, h

    data = Data(train, test, song_ids, artist, pop_rank, emb, has_emb, aud, has_aud)
    with open(cache, "wb") as f:
        pickle.dump(data, f, protocol=4)
    log(f"train {len(train):,} | test {len(test):,} | tracks {len(song_ids):,} | "
        f"emb dim {emb.shape[1]} | audio {'yes' if aud is not None else 'no'}")
    return data


# --------------------------------------------------------------------------- #
# Validation split (identical in every notebook)
# --------------------------------------------------------------------------- #
def get_validation(cfg: Config, data: Data):
    """Return (val, train_rest). Cached so every notebook uses the same split.

    val columns: playlist_id, scenario, title_n, seeds, hidden, part ('A' or 'B').
    Val-A trains the ranker / tunes blend weights, Val-B measures.
    """
    cache = cfg.cache("validation.pkl")
    if cache.exists():
        with open(cache, "rb") as f:
            val, rest_ids = pickle.load(f)
        train_rest = data.train[data.train["playlist_id"].isin(rest_ids)].reset_index(drop=True)
        return val, train_rest

    rng = np.random.default_rng(cfg.seed)
    w = np.array([s[4] for s in SCENARIOS], float)
    w /= w.sum()
    rows = []
    sample = data.train.sample(min(cfg.nval, len(data.train)), random_state=cfg.seed)
    for r in sample.itertuples():
        name, k, has_title, rnd, _ = SCENARIOS[rng.choice(len(SCENARIOS), p=w)]
        items = r.items
        if len(items) <= k + 1:
            continue
        if rnd:
            pos = np.sort(rng.choice(len(items), k, replace=False))
            seeds = [items[i] for i in pos]
        else:
            seeds = items[:k]
        s = set(seeds)
        rows.append(dict(playlist_id=r.playlist_id, scenario=name,
                         title_n=r.title_n if has_title else "",
                         seeds=seeds, hidden=[t for t in items if t not in s]))
    val = pd.DataFrame(rows)
    val["part"] = np.where(np.arange(len(val)) % 2 == 0, "A", "B")
    rest_ids = set(data.train["playlist_id"]) - set(val["playlist_id"])
    with open(cache, "wb") as f:
        pickle.dump((val, rest_ids), f, protocol=4)
    train_rest = data.train[data.train["playlist_id"].isin(rest_ids)].reset_index(drop=True)
    return val, train_rest


# --------------------------------------------------------------------------- #
# Metric
# --------------------------------------------------------------------------- #
_DISC = 1.0 / np.log2(np.arange(2, 52))


def _hm(a, b):
    return 0.0 if a == 0 or b == 0 else 2 * a * b / (a + b)


def evaluate(preds: dict, truth: pd.DataFrame):
    """preds: {playlist_id: [item idx ranked]}. Returns (score, ndcg, recall, per-scenario table)."""
    rows = []
    for r in truth.itertuples():
        hidden = set(r.hidden)
        hits = np.array([t in hidden for t in preds.get(r.playlist_id, [])[:50]], float)
        dcg = (hits * _DISC[:len(hits)]).sum()
        idcg = _DISC[:min(50, len(hidden))].sum()
        rows.append((r.scenario, dcg / idcg, hits.sum() / len(hidden)))
    return _summarise(pd.DataFrame(rows, columns=["scenario", "ndcg", "recall"]))


def evaluate_frame(frame: pd.DataFrame, score_col: str, truth: pd.DataFrame):
    """Fast metric on a candidate frame with a 'label' column (1 = hidden track)."""
    pid = frame["playlist_id"].to_numpy()
    codes, uniq = pd.factorize(pid)
    order = np.lexsort((-frame[score_col].to_numpy(), codes))
    c = codes[order]
    lab = frame["label"].to_numpy()[order]
    starts = np.r_[0, np.flatnonzero(np.diff(c)) + 1]
    rank = np.arange(len(c)) - np.repeat(starts, np.diff(np.r_[starts, len(c)]))
    top = rank < 50
    dcg = np.bincount(c[top], weights=lab[top] / np.log2(rank[top] + 2), minlength=len(uniq))
    hits = np.bincount(c[top], weights=lab[top], minlength=len(uniq))
    got = pd.DataFrame({"playlist_id": uniq, "dcg": dcg, "hits": hits})
    t = truth[["playlist_id", "scenario", "hidden"]].merge(got, on="playlist_id", how="left").fillna(0)
    nh = t["hidden"].map(len).to_numpy()
    idcg = np.array([_DISC[:min(50, n)].sum() for n in nh])
    res = pd.DataFrame({"scenario": t["scenario"], "ndcg": t["dcg"] / idcg, "recall": t["hits"] / nh})
    return _summarise(res)


def _summarise(res: pd.DataFrame):
    per = res.groupby("scenario")[["ndcg", "recall"]].mean()
    per["score"] = [_hm(a, b) for a, b in zip(per["ndcg"], per["recall"])]
    per["playlists"] = res.groupby("scenario").size()
    n, r = res["ndcg"].mean(), res["recall"].mean()
    return _hm(n, r), n, r, per.round(4)


def show_score(name: str, result):
    s, n, r, per = result
    print(f"{name}: SCORE {s:.4f}  |  NDCG@50 {n:.4f}  |  Recall@50 {r:.4f}")
    return per


def log_experiment(cfg: Config, name: str, result, notes: str = ""):
    """Append a line to cache/<tag>/experiments.csv: the team score sheet."""
    s, n, r, per = result
    row = {"time": time.strftime("%Y-%m-%d %H:%M"), "experiment": name, "score": round(s, 4),
           "ndcg": round(n, 4), "recall": round(r, 4), "notes": notes}
    row.update({f"score_{k}": v for k, v in per["score"].items()})
    p = cfg.cache("experiments.csv")
    df = pd.DataFrame([row])
    df.to_csv(p, mode="a", header=not p.exists(), index=False)


# --------------------------------------------------------------------------- #
# Predictions and submission
# --------------------------------------------------------------------------- #
def top50_from_frame(frame: pd.DataFrame, score_col: str) -> dict:
    f = frame[["playlist_id", "item", score_col]].sort_values(
        ["playlist_id", score_col], ascending=[True, False], kind="stable")
    return f.groupby("playlist_id", sort=False)["item"].apply(lambda s: s.to_numpy()[:50].tolist()).to_dict()


def fill_predictions(preds: dict, queries: pd.DataFrame, fallback: np.ndarray) -> dict:
    """Guarantee 50 distinct, non-seed tracks per playlist (fallback = items by popularity)."""
    out = {}
    for r in queries.itertuples():
        seeds = set(r.seeds)
        p = list(dict.fromkeys(t for t in preds.get(r.playlist_id, []) if t not in seeds))[:50]
        if len(p) < 50:
            used = set(p) | seeds
            p += [int(t) for t in fallback[:200 + len(used)] if t not in used][:50 - len(p)]
        out[r.playlist_id] = p
    return out


def write_submission(preds: dict, test: pd.DataFrame, song_ids: np.ndarray, path) -> Path:
    """Write playlist_id,rank,track_id and verify the file."""
    import csv
    path = Path(path)
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["playlist_id", "rank", "track_id"])
        for r in test.itertuples():
            ranked = preds[r.playlist_id]
            assert len(ranked) == 50 and len(set(ranked)) == 50, r.playlist_id
            assert not set(ranked) & set(r.seeds), r.playlist_id
            for k, t in enumerate(ranked, 1):
                w.writerow([r.playlist_id, k, song_ids[t]])
    check_submission(path, test, song_ids)
    return path


def check_submission(path, test: pd.DataFrame, song_ids: np.ndarray):
    sub = pd.read_csv(path, dtype=str)
    assert list(sub.columns) == ["playlist_id", "rank", "track_id"], "wrong header"
    assert len(sub) == 50 * len(test), f"{len(sub)} rows, expected {50 * len(test)}"
    assert set(sub["playlist_id"]) == set(test["playlist_id"]), "playlist ids differ from test"
    assert sub.groupby("playlist_id")["track_id"].nunique().eq(50).all(), "duplicate tracks"
    assert sub["track_id"].isin(set(song_ids)).all(), "unknown track ids"
    print(f"OK  {path}  |  {len(sub):,} rows  |  {sub['playlist_id'].nunique():,} playlists")


def save_json(obj, path):
    with open(path, "w") as f:
        json.dump(obj, f, indent=2)


def load_json(path):
    with open(path) as f:
        return json.load(f)
