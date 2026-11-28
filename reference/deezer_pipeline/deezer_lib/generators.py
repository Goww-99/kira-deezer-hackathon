"""Candidate generators ("scouts"), the candidate-pool builder and the blend.

Every generator returns, for one playlist, a dense score vector over ALL
tracks (or None if it has nothing to say). The builder keeps each
generator's top tracks, takes the union, and records every generator's
score for every candidate, so later stages see complete features.
"""
from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np
import pandas as pd
import scipy.sparse as sp

from .common import Config, Data, log, evaluate_frame


# --------------------------------------------------------------------------- #
# Shared context: the playlist x track matrix and statistics derived from it
# --------------------------------------------------------------------------- #
def build_X(item_lists, n_items):
    rows = np.repeat(np.arange(len(item_lists)), [len(l) for l in item_lists])
    cols = np.fromiter((t for l in item_lists for t in l), dtype=np.int64, count=len(rows))
    X = sp.csr_matrix((np.ones(len(rows), np.float32), (rows, cols)), shape=(len(item_lists), n_items))
    X.data[:] = 1.0
    return X


class Context:
    """Everything generators learn from the training playlists."""

    def __init__(self, data: Data, item_lists, titles, cfg: Config):
        t0 = time.time()
        self.data, self.cfg = data, cfg
        self.X = build_X(item_lists, data.n_items)
        self.Xc = self.X.tocsc()
        self.plen = np.diff(self.X.indptr).astype(np.float32)
        self.pop = np.asarray(self.X.sum(0)).ravel().astype(np.float32)
        self.pop_order = np.argsort(-self.pop, kind="stable")
        self.seen = self.pop_order[self.pop[self.pop_order] > 0]

        # exact-title index: title -> track counts
        t = pd.Series(titles)
        mask = (t != "").to_numpy()
        codes, uniq = pd.factorize(t[mask])
        self.title_list = list(uniq)
        self.title_index = {s: i for i, s in enumerate(self.title_list)}
        G = sp.csr_matrix((np.ones(mask.sum(), np.float32), (codes, np.flatnonzero(mask))),
                          shape=(len(uniq), len(t)))
        self.title_counts = (G @ self.X).tocsr()                       # titles x tracks
        self.title_size = np.asarray(G.sum(1)).ravel().astype(np.float32)
        log(f"context: {len(item_lists):,} playlists, {len(self.seen):,} tracks seen, "
            f"{len(self.title_list):,} distinct titles ({time.time() - t0:.0f}s)")

    def song_homogeneity(self, M, has):
        """How consistent are the playlists a song appears in? cos(song, mean of its playlists)."""
        P = self.X @ M
        P /= np.linalg.norm(P, axis=1, keepdims=True) + 1e-8
        C = self.X.T @ P
        C /= np.linalg.norm(C, axis=1, keepdims=True) + 1e-8
        h = (M * C).sum(1)
        h[~has] = 0
        return h.astype(np.float32)

    def export(self) -> dict:
        out = {"pop": self.pop, "song_hom": self.song_homogeneity(self.data.emb, self.data.has_emb)}
        if self.data.aud is not None:
            out["song_hom_aud"] = self.song_homogeneity(self.data.aud, self.data.has_aud)
        return out


@dataclass
class Query:
    qid: int                 # position in the query table (used by batch-prepared models)
    seeds: np.ndarray        # int64 track indices, in playlist order
    title: str               # normalised title ('' if none)
    ordered: bool            # False for the 'title + 25 random tracks' scenario


# --------------------------------------------------------------------------- #
# Generators
# --------------------------------------------------------------------------- #
class Generator:
    name = "base"
    positive_only = True     # keep only tracks with score > 0 as candidates

    def prepare(self, queries: list[Query]):
        """Optional batch pre-computation before scoring (e.g. encode all titles at once)."""

    def score(self, q: Query):
        raise NotImplementedError


class PopularityGen(Generator):
    """Songs everybody loves. Also the filler for empty slots."""
    name = "pop"

    def __init__(self, ctx: Context):
        self.s = np.log1p(ctx.pop)

    def score(self, q):
        return self.s


class TitleExactGen(Generator):
    """Playlists with exactly this (normalised) title contain these songs."""
    name = "title"

    def __init__(self, ctx: Context):
        self.ctx = ctx

    def score(self, q):
        j = self.ctx.title_index.get(q.title)
        if j is None:
            return None
        return (self.ctx.title_counts[j].toarray().ravel() / (self.ctx.title_size[j] + 5)).astype(np.float32)


class TitleEncoderGen(Generator):
    """Find training titles with a similar MEANING (multilingual sentence model), pool their songs.

    Falls back to character n-gram TF-IDF if sentence-transformers or the model is unavailable.
    """
    name = "title_enc"

    def __init__(self, ctx: Context, cfg: Config):
        self.ctx, self.cfg = ctx, cfg
        self.kind, self.model = "tfidf", None
        if cfg.title_model:
            try:
                from sentence_transformers import SentenceTransformer
                self.model = SentenceTransformer(cfg.title_model)
                self.kind = "st"
            except Exception as e:  # no package, no internet, ...
                log(f"title encoder: falling back to TF-IDF ({type(e).__name__})")
        titles = ctx.title_list or ["_"]
        if self.kind == "st":
            self.E = self.model.encode(titles, batch_size=512, normalize_embeddings=True,
                                       show_progress_bar=False).astype(np.float32)
        else:
            from sklearn.feature_extraction.text import TfidfVectorizer
            self.vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 4),
                                       min_df=2 if len(titles) > 5000 else 1)
            self.E = self.vec.fit_transform(titles).tocsr()
        self.T = ctx.title_counts.multiply(1.0 / (ctx.title_size[:, None] + 5)).tocsr()
        self.cache = {}
        log(f"title encoder: {self.kind}, {len(titles):,} training titles")

    def _encode(self, texts):
        if self.kind == "st":
            return self.model.encode(texts, batch_size=512, normalize_embeddings=True, show_progress_bar=False)
        return self.vec.transform(texts)

    def prepare(self, queries):
        new = sorted({q.title for q in queries if q.title and q.title not in self.cache})
        if not new:
            return
        V = self._encode(new)
        S = self.E @ V.T
        S = S.toarray() if sp.issparse(S) else np.asarray(S)
        k = min(self.cfg.title_k, S.shape[0])
        for j, t in enumerate(new):
            col = S[:, j]
            top = np.argpartition(-col, k - 1)[:k]
            top = top[col[top] >= self.cfg.title_min_sim]
            self.cache[t] = (top, col[top].astype(np.float32))

    def score(self, q):
        if not q.title:
            return None
        if q.title not in self.cache:
            self.prepare([q])
        top, sims = self.cache[q.title]
        if len(top) == 0:
            return None
        return np.asarray(self.T[top].T @ (sims ** 3)).ravel().astype(np.float32)


class CoocGen(Generator):
    """People who added the seed songs also added these (playlist-overlap weighting)."""
    name = "cooc"

    def __init__(self, ctx: Context, cfg: Config):
        self.ctx, self.cfg = ctx, cfg
        self.damp = 1.0 / (ctx.pop ** cfg.cooc_c + 1)

    def score(self, q):
        if len(q.seeds) == 0:
            return None
        rows, cnt = np.unique(self.ctx.Xc[:, q.seeds].indices, return_counts=True)
        if len(rows) == 0:
            return None
        w = cnt.astype(np.float32) ** self.cfg.cooc_b / self.ctx.plen[rows] ** self.cfg.cooc_a
        rows, w = _cap(rows, w, self.cfg.knn_max_rows)
        return (self.ctx.X[rows].T @ w) * self.damp


def _cap(rows, w, m):
    if len(rows) > m:
        keep = np.argpartition(-w, m)[:m]
        return rows[keep], w[keep]
    return rows, w


class ItemKNNGen(Generator):
    """vl6 item-item kNN: cosine between song columns, damped by popularity^-(1-beta)."""
    name = "item_knn"

    def __init__(self, ctx: Context, cfg: Config):
        self.ctx, self.cfg = ctx, cfg
        p = np.maximum(ctx.pop, 1e-9)
        self.inv_sqrt = (1.0 / np.sqrt(p)).astype(np.float32)
        self.damp = (self.inv_sqrt * p ** -(1 - cfg.item_knn_beta)).astype(np.float32)
        self.damp[ctx.pop == 0] = 0

    def score(self, q):
        if len(q.seeds) == 0:
            return None
        sub = self.ctx.Xc[:, q.seeds]
        col_w = np.repeat(self.inv_sqrt[q.seeds], np.diff(sub.indptr))
        rows, inv = np.unique(sub.indices, return_inverse=True)
        if len(rows) == 0:
            return None
        w = np.bincount(inv, weights=col_w).astype(np.float32)
        rows, w = _cap(rows, w, self.cfg.knn_max_rows)
        return (self.ctx.X[rows].T @ w) * self.damp


class UserKNNGen(Generator):
    """vl6 user-user kNN: similar playlists vote for their songs, damped by popularity^-(1-beta)."""
    name = "user_knn"

    def __init__(self, ctx: Context, cfg: Config):
        self.ctx, self.cfg = ctx, cfg
        p = np.maximum(ctx.pop, 1e-9)
        self.damp = (p ** -(1 - cfg.user_knn_beta)).astype(np.float32)
        self.damp[ctx.pop == 0] = 0

    def score(self, q):
        if len(q.seeds) == 0:
            return None
        rows, cnt = np.unique(self.ctx.Xc[:, q.seeds].indices, return_counts=True)
        if len(rows) == 0:
            return None
        w = cnt.astype(np.float32) / np.sqrt(self.ctx.plen[rows])
        rows, w = _cap(rows, w, self.cfg.knn_max_rows)
        return (self.ctx.X[rows].T @ w) * self.damp


class EASEGen(Generator):
    """EASE linear autoencoder on the most popular tracks (closed form, GPU if available).

    With cfg.use_sansa=True and `pip install sansa`, SANSA is used on all seen tracks instead.
    """
    name = "ease"
    positive_only = False

    def __init__(self, ctx: Context, cfg: Config):
        self.ctx, self.cfg = ctx, cfg
        self.sansa = None
        if cfg.use_sansa:
            try:
                self._fit_sansa()
                return
            except Exception as e:
                log(f"SANSA unavailable ({type(e).__name__}: {e}); using EASE")
        self._fit_ease()

    def _fit_ease(self):
        t0 = time.time()
        items = self.ctx.pop_order[:self.cfg.ease_items]
        self.items = items[self.ctx.pop[items] > 0]
        self.pos = np.full(self.ctx.data.n_items, -1)
        self.pos[self.items] = np.arange(len(self.items))
        Xk = self.ctx.Xc[:, self.items]
        G = (Xk.T @ Xk).toarray().astype(np.float32)
        try:
            import torch
            dev = "cuda" if torch.cuda.is_available() else "cpu"
            Gt = torch.from_numpy(G).to(dev)
            Gt.diagonal().add_(self.cfg.ease_lambda)
            P = torch.linalg.inv(Gt)
            B = P / (-torch.diagonal(P))
            B.fill_diagonal_(0)
            self.B = B.cpu().numpy()
        except ImportError:
            G[np.diag_indices_from(G)] += self.cfg.ease_lambda
            P = np.linalg.inv(G)
            B = P / (-np.diag(P))
            np.fill_diagonal(B, 0)
            self.B = B.astype(np.float32)
        log(f"EASE on {len(self.items):,} tracks ({time.time() - t0:.0f}s)")

    def _fit_sansa(self):
        from sansa import (SANSA, SANSAConfig, ICFGramianFactorizerConfig,
                           UMRUnitLowerTriangleInverterConfig)
        t0 = time.time()
        conf = SANSAConfig(l2=self.cfg.ease_lambda, weight_matrix_density=5e-5,
                           gramian_factorizer_config=ICFGramianFactorizerConfig(factorization_shift_step=1e-3,
                                                                                factorization_shift_multiplier=2.0),
                           lower_triangle_inverter_config=UMRUnitLowerTriangleInverterConfig(scans=1,
                                                                                            finetune_steps=5))
        self.sansa = SANSA(conf)
        self.sansa.fit(self.ctx.X)
        log(f"SANSA on all tracks ({time.time() - t0:.0f}s)")

    def score(self, q):
        if len(q.seeds) == 0:
            return None
        if self.sansa is not None:
            x = sp.csr_matrix((np.ones(len(q.seeds), np.float32), (np.zeros(len(q.seeds), int), q.seeds)),
                              shape=(1, self.ctx.data.n_items))
            return np.asarray(self.sansa.forward(x).toarray()).ravel().astype(np.float32)
        p = self.pos[q.seeds]
        p = p[p >= 0]
        if len(p) == 0:
            return None
        s = self.B[p].sum(0)
        out = np.full(self.ctx.data.n_items, s.min() - 1e-3, np.float32)
        out[self.items] = s
        return out


class EmbKNNGen(Generator):
    """Songs close to the seeds on an embedding 'map' (collaborative or audio)."""

    def __init__(self, ctx: Context, cfg: Config, M, has, name="emb"):
        self.name, self.M, self.has, self.n = name, M, has, ctx.data.n_items
        self.items = ctx.seen[has[ctx.seen]][:cfg.emb_top]
        self.M_items = M[self.items]

    def score(self, q):
        seeds = q.seeds[self.has[q.seeds]] if len(q.seeds) else q.seeds
        if len(seeds) == 0:
            return None
        w = np.linspace(0.5, 1.0, len(seeds), dtype=np.float32) if q.ordered else np.ones(len(seeds), np.float32)
        c = (self.M[seeds] * w[:, None]).sum(0)
        c /= np.linalg.norm(c) + 1e-8
        out = np.zeros(self.n, np.float32)
        out[self.items] = np.maximum(self.M_items @ c, 0)
        return out


class ArtistGen(Generator):
    """More songs from the artists already in the playlist."""
    name = "artist"

    def __init__(self, ctx: Context):
        self.ctx = ctx
        order = ctx.seen
        a = ctx.data.artist[order]
        srt = np.argsort(a, kind="stable")
        a_s, o_s = a[srt], order[srt]
        starts = np.r_[0, np.flatnonzero(np.diff(a_s)) + 1]
        ends = np.r_[starts[1:], len(a_s)]
        self.top = {a_s[s]: o_s[s:min(e, s + 50)] for s, e in zip(starts, ends)}

    def score(self, q):
        if len(q.seeds) == 0:
            return None
        arts, cnt = np.unique(self.ctx.data.artist[q.seeds], return_counts=True)
        out = np.zeros(self.ctx.data.n_items, np.float32)
        for a, c in zip(arts, cnt):
            items = self.top.get(a)
            if items is not None:
                out[items] += c * np.log1p(self.ctx.pop[items])
        return out if out.any() else None


def make_generators(names, ctx: Context, data: Data, cfg: Config):
    """Build the generators listed in `names` (order is kept)."""
    gens = []
    for n in names:
        if n == "pop":
            gens.append(PopularityGen(ctx))
        elif n == "title":
            gens.append(TitleExactGen(ctx))
        elif n == "title_enc":
            gens.append(TitleEncoderGen(ctx, cfg))
        elif n == "cooc":
            gens.append(CoocGen(ctx, cfg))
        elif n == "item_knn":
            gens.append(ItemKNNGen(ctx, cfg))
        elif n == "user_knn":
            gens.append(UserKNNGen(ctx, cfg))
        elif n == "ease":
            gens.append(EASEGen(ctx, cfg))
        elif n == "emb":
            gens.append(EmbKNNGen(ctx, cfg, data.emb, data.has_emb, "emb"))
        elif n == "audio" and data.aud is not None:
            gens.append(EmbKNNGen(ctx, cfg, data.aud, data.has_aud, "audio"))
        elif n == "artist":
            gens.append(ArtistGen(ctx))
        elif n == "audio":
            log("audio embeddings not loaded: skipping 'audio' generator")
        else:
            raise ValueError(f"unknown generator {n}")
    return gens


# --------------------------------------------------------------------------- #
# Candidate builder
# --------------------------------------------------------------------------- #
def to_queries(df: pd.DataFrame) -> list[Query]:
    return [Query(i, np.asarray(r.seeds, np.int64), r.title_n, r.scenario != "title_25rand")
            for i, r in enumerate(df.itertuples())]


def _topk(d, k, seeds, positive_only):
    s = d.copy()
    if len(seeds):
        s[seeds] = -np.inf
    k = min(k, len(s) - 1)
    idx = np.argpartition(-s, k)[:k]
    idx = idx[np.isfinite(s[idx])]
    if positive_only:
        idx = idx[s[idx] > 0]
    return idx


def build_candidates(gens, df: pd.DataFrame, cfg: Config, with_labels: bool = False,
                     log_every: int = 2000) -> pd.DataFrame:
    """One row per (playlist, candidate track) with every generator's score (columns s_<name>).

    df needs: playlist_id, seeds, title_n, scenario (+ hidden if with_labels).
    Rows of one playlist are contiguous and in the same order as df.
    """
    queries = to_queries(df)
    for g in gens:
        g.prepare(queries)
    names = [g.name for g in gens]
    frames, t0 = [], time.time()
    hidden = df["hidden"].tolist() if with_labels else None
    pids = df["playlist_id"].tolist()
    for i, q in enumerate(queries):
        dense = {g.name: g.score(q) for g in gens}
        pool = []
        for g in gens:
            d = dense[g.name]
            if d is not None:
                k = cfg.n_pop_cand if g.name == "pop" else cfg.n_cand
                pool.append(_topk(d, k, q.seeds, g.positive_only))
        cand = np.unique(np.concatenate(pool)) if pool else np.zeros(0, np.int64)
        cols = {"item": cand.astype(np.int64)}
        for n in names:
            d = dense[n]
            cols[f"s_{n}"] = d[cand].astype(np.float32) if d is not None else np.zeros(len(cand), np.float32)
        f = pd.DataFrame(cols)
        f.insert(0, "playlist_id", pids[i])
        if with_labels:
            f["label"] = np.isin(cand, hidden[i]).astype(np.int8)
        frames.append(f)
        if log_every and (i + 1) % log_every == 0:
            log(f"  candidates: {i + 1:,}/{len(queries):,} playlists ({time.time() - t0:.0f}s)")
    out = pd.concat(frames, ignore_index=True)
    log(f"candidates: {len(out):,} rows, {len(out) / max(len(queries), 1):.0f} per playlist "
        f"({time.time() - t0:.0f}s)")
    return out


def rank_within(frame: pd.DataFrame, col: str) -> np.ndarray:
    """0-based rank of each row inside its playlist by `col` (descending). Rows must be contiguous."""
    codes = pd.factorize(frame["playlist_id"].to_numpy())[0]
    order = np.lexsort((-frame[col].to_numpy(), codes))
    c = codes[order]
    starts = np.r_[0, np.flatnonzero(np.diff(c)) + 1]
    r_sorted = np.arange(len(c)) - np.repeat(starts, np.diff(np.r_[starts, len(c)]))
    rank = np.empty(len(c), np.int32)
    rank[order] = r_sorted
    return rank


def candidate_recall(frame: pd.DataFrame, truth: pd.DataFrame, names, k: int) -> pd.DataFrame:
    """Share of hidden tracks found in each generator's top-k, and in the whole pool."""
    nh = truth.set_index("playlist_id")["hidden"].map(len)
    scen = truth.set_index("playlist_id")["scenario"]
    out = {}
    for n in names:
        r = rank_within(frame, f"s_{n}")
        ok = (r < k) & (frame[f"s_{n}"].to_numpy() != 0)
        hits = pd.Series(frame["label"].to_numpy() * ok).groupby(frame["playlist_id"].to_numpy()).sum()
        out[n] = (hits.reindex(nh.index).fillna(0) / nh).groupby(scen).mean()
    hits = frame.groupby("playlist_id")["label"].sum()
    out["POOL"] = (hits.reindex(nh.index).fillna(0) / nh).groupby(scen).mean()
    return pd.DataFrame(out).round(3)


# --------------------------------------------------------------------------- #
# Blend: z-score each generator inside a playlist, weighted sum per scenario
# --------------------------------------------------------------------------- #
def add_zscores(frame: pd.DataFrame, names) -> pd.DataFrame:
    cols = [f"s_{n}" for n in names]
    g = frame.groupby("playlist_id", sort=False)[cols]
    mean, std = g.transform("mean"), g.transform("std").fillna(0)
    z = ((frame[cols] - mean) / (std + 1e-6)).astype(np.float32)
    z.columns = [f"z_{n}" for n in names]
    for c in z.columns:
        frame[c] = z[c].to_numpy()
    return frame


def apply_blend(frame: pd.DataFrame, scenario_of_pid: dict, weights: dict, out_col="blend") -> pd.DataFrame:
    """weights: {scenario: {generator: weight}}; scenarios missing from `weights` use weights['default']."""
    scen = frame["playlist_id"].map(scenario_of_pid).to_numpy()
    out = np.zeros(len(frame), np.float32)
    for s in np.unique(scen):
        m = scen == s
        w = weights.get(s, weights["default"])
        for n, v in w.items():
            if v and f"z_{n}" in frame:
                out[m] += v * frame.loc[m, f"z_{n}"].to_numpy()
    frame[out_col] = out
    return frame


def tune_weights(frame: pd.DataFrame, truth: pd.DataFrame, names, start: dict,
                 grid=(0.0, 0.1, 0.2, 0.3, 0.5, 0.8, 1.0), rounds: int = 2, max_playlists: int = 3000,
                 seed: int = 42) -> dict:
    """Greedy coordinate search of blend weights per scenario (vl6 style, small grid to avoid overfitting)."""
    rng = np.random.default_rng(seed)
    result = {"default": dict(start["default"])}
    for scen, tr in truth.groupby("scenario"):
        if len(tr) > max_playlists:
            tr = tr.iloc[rng.choice(len(tr), max_playlists, replace=False)]
        f = frame[frame["playlist_id"].isin(set(tr["playlist_id"]))].copy()
        Z = {n: f[f"z_{n}"].to_numpy() for n in names}
        w = dict(start.get(scen, start["default"]))
        w = {n: w.get(n, 0.0) for n in names}

        def score(wd):
            f["_b"] = sum(v * Z[n] for n, v in wd.items() if v) if any(wd.values()) else 0.0
            return evaluate_frame(f, "_b", tr)[0]

        best = score(w)
        for _ in range(rounds):
            for n in names:
                for v in grid:
                    if v == w[n]:
                        continue
                    trial = dict(w, **{n: v})
                    s = score(trial)
                    if s > best + 1e-5:
                        best, w = s, trial
        result[scen] = {n: v for n, v in w.items() if v}
        log(f"  tuned {scen:<13} score {best:.4f}  weights {result[scen]}")
    return result
