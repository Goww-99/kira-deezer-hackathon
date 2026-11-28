"""SASRec: a small causal Transformer that reads the seed tracks in order (level 4).

* Vocabulary: tracks seen at least ``sequence.min_count`` times in the training playlists (most frequent
  first, capped at ``max_vocab``); local id 0 is padding. Out-of-vocabulary tracks are ignored.
* Training: sampled-softmax cross-entropy with ``n_neg`` shared negatives per batch. ``target="future"`` (vl6
  trick): each position predicts a random *later* track of the playlist instead of only the next one.
* Inference: the hidden state after the last known seed is the playlist vector; a track's score is the dot
  product with its embedding.
* Device: ``sequence.device`` = auto -> CUDA, then Apple MPS, then CPU.
* Save / load (``save`` / ``load``): ``<path>.pt`` holds the weights, the vocabulary and the settings used, so
  a model trained once (e.g. on the Mac GPU or Colab) is reused without retraining.

This module is the only place besides ``data/``, ``submission/`` and ``evaluation/reports.py`` that does I/O
(model save / load), as allowed by HANDOVER section 4.2.
"""

from __future__ import annotations

import math
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np

from deezer_apc.config import SequenceSettings
from deezer_apc.domain.types import Playlists
from deezer_apc.logging_utils import get_logger

log = get_logger(__name__)
FUTURE, NEXT = "future", "next"
MASKED_LOGIT = -1e9
"""Logit given to a sampled negative that equals the positive (removes it from the softmax)."""
RUNTIME_FIELDS = frozenset({"device", "refit_full", "infer_batch", "score_chunk_rows"})
"""Sequence settings that do not change the trained model (ignored when matching a saved model)."""
GRAD_CLIP = 1.0
WEIGHT_DECAY = 0.01
EMB_INIT_STD = 0.02


def _torch():
    import torch

    return torch


def pick_device(requested: str) -> str:
    """``auto`` -> ``cuda`` if available, else ``mps`` (Apple GPU), else ``cpu``; explicit values are kept."""
    if requested != "auto":
        return requested
    torch = _torch()
    if torch.cuda.is_available():
        return "cuda"
    mps = getattr(torch.backends, "mps", None)
    if mps is not None and mps.is_available():
        return "mps"
    return "cpu"


def model_identity(settings: SequenceSettings) -> dict:
    """The sequence settings that define a trained model (runtime-only fields removed)."""
    return {k: v for k, v in asdict(settings).items() if k not in RUNTIME_FIELDS}


def build_vocabulary(train: Playlists, n_items: int, settings: SequenceSettings) -> np.ndarray:
    """Sorted catalogue indices of the vocabulary (local id = position + 1)."""
    counts = np.bincount(train.items, minlength=n_items)
    keep = np.flatnonzero(counts >= settings.min_count)
    keep = keep[np.argsort(-counts[keep], kind="stable")][: settings.max_vocab]
    return np.sort(keep).astype(np.int64)


def _network(n_tokens: int, s: SequenceSettings):
    torch = _torch()
    nn = torch.nn

    class SASRecNet(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.item = nn.Embedding(n_tokens, s.dim, padding_idx=0)
            self.pos = nn.Embedding(s.max_len + 1, s.dim)
            layer = nn.TransformerEncoderLayer(
                s.dim, s.heads, 4 * s.dim, s.dropout, batch_first=True, norm_first=True
            )
            self.encoder = nn.TransformerEncoder(layer, s.layers, enable_nested_tensor=False)
            self.norm = nn.LayerNorm(s.dim)
            self.drop = nn.Dropout(s.dropout)
            nn.init.normal_(self.item.weight, std=EMB_INIT_STD)

        def forward(self, seq):  # (B, L) right-padded with 0 -> (B, L, dim)
            length = seq.size(1)
            pos = torch.arange(length, device=seq.device)
            h = self.drop(self.item(seq) * math.sqrt(s.dim) + self.pos(pos)[None])
            # built on CPU then moved: boolean triu is not implemented on MPS in some PyTorch versions
            causal = torch.ones(length, length, dtype=torch.bool).triu(1).to(seq.device)
            return self.norm(self.encoder(h, mask=causal, src_key_padding_mask=seq == 0))

    return SASRecNet()


class SASRecModel:
    """Vocabulary + network + training / scoring helpers."""

    def __init__(self, vocab: np.ndarray, n_items: int, settings: SequenceSettings, seed: int) -> None:
        torch = _torch()
        self.settings, self.seed, self.n_items = settings, seed, n_items
        self.vocab = np.asarray(vocab, np.int64)
        self.to_local = np.zeros(n_items, np.int64)
        self.to_local[self.vocab] = np.arange(1, len(self.vocab) + 1)
        self.device = pick_device(settings.device)
        torch.manual_seed(seed)
        self.net = _network(len(self.vocab) + 1, settings).to(self.device)
        log.info("SASRec: vocabulary %s tracks, device %s", f"{len(self.vocab):,}", self.device)

    # ------------------------------------------------------------------ data
    def encode(self, tracks: np.ndarray) -> np.ndarray:
        """Local ids of the in-vocabulary tracks, order kept."""
        local = self.to_local[np.asarray(tracks, np.int64)]
        return local[local > 0]

    def _sequences(self, playlists: Playlists) -> list[np.ndarray]:
        limit = self.settings.max_len + 1
        out = []
        for i in range(len(playlists)):
            seq = self.encode(playlists.tracks(i))[:limit]
            if len(seq) >= 2:
                out.append(seq)
        return out

    @staticmethod
    def _pad(batch: list[np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
        lengths = np.array([len(s) for s in batch])
        arr = np.zeros((len(batch), lengths.max()), np.int64)
        for i, s in enumerate(batch):
            arr[i, : len(s)] = s
        return arr, lengths

    def _targets(self, arr: np.ndarray, lengths: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        """(B, L-1) targets: next track, or a uniformly random later track (``future``); 0 = padding."""
        if self.settings.target == NEXT:
            return arr[:, 1:].copy()
        b, width = arr.shape[0], arr.shape[1] - 1
        t = np.arange(width)[None, :]
        later = lengths[:, None] - t - 1  # number of tracks after position t
        pick = t + 1 + np.floor(rng.random((b, width)) * np.maximum(later, 1)).astype(np.int64)
        pick = np.minimum(pick, arr.shape[1] - 1)
        targets = np.take_along_axis(arr, pick, axis=1)
        targets[later <= 0] = 0
        return targets

    # ------------------------------------------------------------------ training
    def fit(self, train: Playlists) -> SASRecModel:
        """Train on the given playlists (stops after ``epochs`` or ``max_hours``)."""
        torch = _torch()
        s = self.settings
        rng = np.random.default_rng(self.seed)
        seqs = self._sequences(train)
        steps = max(math.ceil(len(seqs) / s.batch_size), 1)
        opt = torch.optim.AdamW(self.net.parameters(), lr=s.lr, weight_decay=WEIGHT_DECAY)
        sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=s.lr, total_steps=steps * s.epochs)
        deadline = time.time() + s.max_hours * 3600
        vocab_size = len(self.vocab)
        log.info("SASRec training: %s sequences, %d steps x %d epochs", f"{len(seqs):,}", steps, s.epochs)
        self.net.train()
        start = time.perf_counter()
        for epoch in range(s.epochs):
            order = rng.permutation(len(seqs))
            total, done = 0.0, 0
            for b in range(steps):
                arr, lengths = self._pad([seqs[i] for i in order[b * s.batch_size : (b + 1) * s.batch_size]])
                targets = torch.from_numpy(self._targets(arr, lengths, rng)).to(self.device)
                hidden = self.net(torch.from_numpy(arr[:, :-1]).to(self.device))
                mask = targets > 0
                h, pos = hidden[mask], targets[mask]
                emb = self.net.item.weight
                neg = torch.randint(1, vocab_size + 1, (s.n_neg,), device=self.device)
                logits = torch.cat(
                    [
                        (h * emb[pos]).sum(-1, keepdim=True),
                        (h @ emb[neg].T).masked_fill(neg[None, :] == pos[:, None], MASKED_LOGIT),
                    ],
                    dim=1,
                )
                loss = torch.nn.functional.cross_entropy(
                    logits, torch.zeros(len(pos), dtype=torch.long, device=self.device)
                )
                opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.net.parameters(), GRAD_CLIP)
                opt.step()
                sched.step()
                total, done = total + float(loss.item()), done + 1
                if time.time() > deadline:
                    break
            log.info(
                "SASRec epoch %d/%d: loss %.4f (%.0fs)",
                epoch + 1,
                s.epochs,
                total / max(done, 1),
                time.perf_counter() - start,
            )
            if time.time() > deadline:
                log.warning("SASRec: max_hours reached, stopping early")
                break
        self.net.eval()
        return self

    # ------------------------------------------------------------------ inference
    def playlist_vectors(self, queries: Playlists, batch_size: int) -> tuple[np.ndarray, np.ndarray]:
        """``(H, ok)``: (n, dim) state after the last known seed (of the last ``max_len``); ok = has one."""
        torch = _torch()
        enc = [self.encode(queries.tracks(i))[-self.settings.max_len :] for i in range(len(queries))]
        ok = np.array([len(e) > 0 for e in enc], bool)
        out = np.zeros((len(enc), self.settings.dim), np.float32)
        rows = np.flatnonzero(ok)
        with torch.no_grad():
            for b in range(0, len(rows), batch_size):
                ids = rows[b : b + batch_size]
                arr, lengths = self._pad([enc[i] for i in ids])
                hidden = self.net(torch.from_numpy(arr).to(self.device))
                last = torch.from_numpy(lengths - 1).to(self.device)
                out[ids] = hidden[torch.arange(len(ids), device=self.device), last].cpu().numpy()
        return out, ok

    def item_vectors(self) -> np.ndarray:
        """(V + 1, dim) track embeddings (row 0 = padding)."""
        return self.net.item.weight.detach().cpu().numpy().astype(np.float32)

    def score_pairs(
        self, vectors: np.ndarray, ok: np.ndarray, query_rows: np.ndarray, items: np.ndarray, chunk: int
    ) -> np.ndarray:
        """Score of each (query row, track) pair; NaN if the track is out of vocabulary or no seed known."""
        emb = self.item_vectors()
        local = self.to_local[np.asarray(items, np.int64)]
        out = np.full(len(items), np.nan, np.float32)
        for a in range(0, len(items), chunk):
            q, loc = query_rows[a : a + chunk], local[a : a + chunk]
            valid = (loc > 0) & ok[q]
            scores = np.einsum("ij,ij->i", vectors[q[valid]], emb[loc[valid]])
            block = np.full(len(q), np.nan, np.float32)
            block[valid] = scores
            out[a : a + chunk] = block
        return out

    def score_pairs_with_cosine(
        self, vectors: np.ndarray, ok: np.ndarray, query_rows: np.ndarray, items: np.ndarray, chunk: int
    ) -> tuple[np.ndarray, np.ndarray]:
        """``(dot, cosine)`` per (query row, track) pair; NaN where out of vocabulary or no seed known.

        Both are independent of the candidate pool (unlike within-playlist ranks), so they stay comparable
        between full validation pools and sampled training rows.
        """
        dot = self.score_pairs(vectors, ok, query_rows, items, chunk)
        emb_norm = np.linalg.norm(self.item_vectors(), axis=1)
        vec_norm = np.linalg.norm(vectors, axis=1)
        local = self.to_local[np.asarray(items, np.int64)]
        denom = vec_norm[query_rows] * emb_norm[local]
        cos = np.where(denom > 0, dot / np.where(denom > 0, denom, 1.0), np.nan).astype(np.float32)
        return dot, cos

    def top_tracks(
        self, vectors: np.ndarray, ok: np.ndarray, queries: Playlists, k: int, batch: int
    ) -> np.ndarray:
        """(n, k) best tracks per playlist, seeds excluded; ``-1`` rows where the playlist has no vector."""
        emb = self.item_vectors()[1:]
        out = np.full((len(queries), k), -1, np.int64)
        rows = np.flatnonzero(ok)
        for b in range(0, len(rows), batch):
            ids = rows[b : b + batch]
            scores = vectors[ids] @ emb.T
            for j, i in enumerate(ids):
                seeds = self.to_local[queries.tracks(int(i))]
                scores[j, seeds[seeds > 0] - 1] = -np.inf
            best = np.argpartition(-scores, min(k, scores.shape[1] - 1), axis=1)[:, :k]
            order = np.argsort(-np.take_along_axis(scores, best, axis=1), axis=1)
            out[ids] = self.vocab[np.take_along_axis(best, order, axis=1)]
        return out

    # ------------------------------------------------------------------ persistence
    def save(self, path: str | Path, meta: dict) -> None:
        """Write weights, vocabulary, settings and ``meta`` (e.g. split id) to ``path``."""
        torch = _torch()
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "state": {k: v.cpu() for k, v in self.net.state_dict().items()},
                "vocab": self.vocab,
                "settings": asdict(self.settings),
                "n_items": self.n_items,
                "seed": self.seed,
                "meta": meta,
            },
            path,
        )

    @classmethod
    def load(
        cls, path: str | Path, settings: SequenceSettings, n_items: int, meta: dict
    ) -> SASRecModel | None:
        """Model at ``path`` if its training settings, ``n_items`` and ``meta`` match, else None."""
        torch = _torch()
        path = Path(path)
        if not path.exists():
            return None
        blob = torch.load(path, map_location="cpu", weights_only=False)
        wanted = model_identity(settings)
        saved = {k: v for k, v in blob["settings"].items() if k not in RUNTIME_FIELDS}
        if saved != wanted or blob["n_items"] != n_items or blob["meta"] != meta:
            log.info("SASRec: saved model at %s does not match the current settings/data: retraining", path)
            return None
        model = cls(blob["vocab"], n_items, settings, blob["seed"])
        model.net.load_state_dict(blob["state"])
        model.net.eval()
        log.info("SASRec: loaded %s", path)
        return model
