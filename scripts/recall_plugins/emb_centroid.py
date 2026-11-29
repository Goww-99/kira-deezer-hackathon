"""emb_centroid: inject the nearest popular tracks to the playlist's mean embedding (new candidates).

Query vector per playlist = mean collaborative embedding of its seeds (``source="seeds"``; playlists without
seeds fall back to the frame's current top-10, i.e. pseudo-relevance feedback), or always the frame's top-10
(``source="top10"``), or both averaged (``source="mix"``). The nearest tracks by cosine among the ``POOL``
most popular tracks that are neither seeds nor already in the frame are inserted at position ``pos``.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from deezer_apc.domain.types import ITEM, PLAYLIST_ID

from . import Ctx

NAME = "emb_centroid"
GRID: list[dict] = [
    {"n": 2, "pos": 48, "source": "seeds"},  # conservative
    {"n": 3, "pos": 25, "source": "seeds"},
    {"n": 3, "pos": 45, "source": "seeds"},
    {"n": 8, "pos": 25, "source": "seeds"},
    {"n": 8, "pos": 45, "source": "seeds"},
    {"n": 3, "pos": 45, "source": "top10"},
    {"n": 8, "pos": 45, "source": "top10"},
    {"n": 3, "pos": 25, "source": "mix"},
    {"n": 3, "pos": 45, "source": "mix"},
    {"n": 8, "pos": 45, "source": "mix"},
]

POOL = 150_000  # searchable set = most popular tracks
TOPK = 300  # neighbours kept per playlist before filtering seeds / frame items
CHUNK = 500  # playlists per matmul batch
PRF = 10  # frame items used as pseudo-relevance feedback

_POOL_CACHE: dict[int, tuple[np.ndarray, np.ndarray]] = {}
_NN_CACHE: dict[tuple[int, str, str], np.ndarray] = {}


def _pool(ctx: Ctx) -> tuple[np.ndarray, np.ndarray]:
    """(item ids, (n_pool, d) float32 vectors) of the most popular tracks with a non-zero embedding."""
    key = id(ctx)
    if key not in _POOL_CACHE:
        pop = np.asarray(ctx.pop)
        k = min(POOL, len(pop))
        idx = np.argpartition(-pop, k - 1)[:k] if k < len(pop) else np.arange(len(pop))
        idx = np.sort(idx).astype(np.int64)
        vec = np.asarray(ctx.vectors(idx), np.float32)
        ok = np.abs(vec).sum(axis=1) > 0
        _POOL_CACHE.clear()  # one ctx at a time keeps memory bounded
        _POOL_CACHE[key] = (idx[ok], np.ascontiguousarray(vec[ok]))
    return _POOL_CACHE[key]


def _mean_vectors(ctx: Ctx, groups: list[np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    """(n, d) summed vectors per group (one batched ``ctx.vectors`` call), group sizes."""
    sizes = np.array([len(g) for g in groups], np.int64)
    flat = np.concatenate(groups).astype(np.int64) if sizes.sum() else np.zeros(0, np.int64)
    vec = np.asarray(ctx.vectors(flat), np.float32) if len(flat) else np.zeros((0, 1), np.float32)
    d = vec.shape[1] if len(flat) else _pool(ctx)[1].shape[1]
    out = np.zeros((len(groups), d), np.float32)
    nz = sizes > 0
    if nz.any():
        starts = np.r_[0, np.cumsum(sizes)[:-1]][nz]
        out[nz] = np.add.reduceat(vec, starts, axis=0)
    return out, sizes


def _queries(frame: pd.DataFrame, ctx: Ctx, pids: list[str], source: str) -> np.ndarray:
    """(n, d) L2-normalised query vectors (zero rows when nothing to average)."""
    top = frame.sort_values([PLAYLIST_ID, "s"], ascending=[True, False]).groupby(PLAYLIST_ID, sort=False)
    top_items = {pid: g[ITEM].to_numpy()[:PRF] for pid, g in top}
    seeds = [np.asarray(ctx.seeds(p)) for p in pids]
    prf = [top_items.get(p, np.zeros(0, np.int64)) for p in pids]
    s_sum, s_n = _mean_vectors(ctx, seeds)
    t_sum, t_n = _mean_vectors(ctx, prf)
    s_mean = s_sum / np.maximum(s_n, 1)[:, None]
    t_mean = t_sum / np.maximum(t_n, 1)[:, None]
    if source == "top10":
        q = t_mean
    elif source == "mix":
        q = np.where((s_n > 0)[:, None], 0.5 * (s_mean + t_mean), t_mean)
    else:
        q = np.where((s_n > 0)[:, None], s_mean, t_mean)
    norm = np.linalg.norm(q, axis=1, keepdims=True)
    return (q / np.maximum(norm, 1e-12)).astype(np.float32)


def _neighbours(frame: pd.DataFrame, ctx: Ctx, pids: list[str], source: str) -> dict[str, np.ndarray]:
    """pid -> nearest pool items by cosine (best first), cached by (ctx, pid, source)."""
    todo = [p for p in pids if (id(ctx), p, source) not in _NN_CACHE]
    if todo:
        items, mat = _pool(ctx)
        q = _queries(frame, ctx, todo, source)
        k = min(TOPK, len(items))
        for a in range(0, len(todo), CHUNK):
            sim = q[a : a + CHUNK] @ mat.T
            part = (
                np.argpartition(-sim, k - 1, axis=1)[:, :k]
                if k < len(items)
                else np.tile(np.arange(len(items)), (len(sim), 1))
            )
            order = np.argsort(-np.take_along_axis(sim, part, axis=1), axis=1)
            best = np.take_along_axis(part, order, axis=1)
            for r, pid in enumerate(todo[a : a + CHUNK]):
                empty = not q[a + r].any()
                _NN_CACHE[(id(ctx), pid, source)] = np.zeros(0, np.int64) if empty else items[best[r]]
    return {p: _NN_CACHE[(id(ctx), p, source)] for p in pids}


def apply(frame: pd.DataFrame, ctx: Ctx, params: dict) -> pd.DataFrame:
    """Add up to ``n`` new nearest-to-centroid tracks per playlist at position ``pos``."""
    n, pos, source = int(params.get("n", 3)), float(params.get("pos", 45)), str(params.get("source", "seeds"))
    frame = frame[[PLAYLIST_ID, ITEM, "s"]]
    pids = [str(p) for p in frame[PLAYLIST_ID].unique()]
    if not pids or n <= 0:
        return frame
    nn = _neighbours(frame, ctx, pids, source)
    in_frame = frame.groupby(PLAYLIST_ID, sort=False)[ITEM].agg(lambda x: set(x.tolist())).to_dict()
    add_pid, add_item, add_s = [], [], []
    for pid in pids:
        banned = in_frame.get(pid, set()) | set(np.asarray(ctx.seeds(pid)).tolist())
        j = 0
        for it in nn[pid]:
            it = int(it)
            if it in banned:
                continue
            add_pid.append(pid)
            add_item.append(it)
            add_s.append(-(pos - 0.5) - j * 1e-3)
            j += 1
            if j >= n:
                break
    if not add_pid:
        return frame
    add = pd.DataFrame({PLAYLIST_ID: add_pid, ITEM: np.array(add_item, np.int64), "s": add_s})
    return pd.concat([frame, add], ignore_index=True)
