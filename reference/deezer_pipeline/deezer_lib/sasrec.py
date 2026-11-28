"""SASRec (self-attentive sequential recommendation) for notebook 4.

A small Transformer reads the seed songs IN ORDER and predicts the songs that come next.
Trained with sampled-softmax cross-entropy and many negatives, which recent work shows
beats BERT4Rec and the original one-negative SASRec loss.

Used in two ways: as an extra candidate generator, and as features for the ranker.
"""
from __future__ import annotations

import math
import time
from dataclasses import dataclass

import numpy as np

from .common import log
from .generators import Generator, Query


@dataclass
class SASRecConfig:
    dim: int = 128
    layers: int = 2
    heads: int = 2
    dropout: float = 0.2
    max_len: int = 50              # seed songs seen by the model (test has at most 25)
    min_count: int = 3             # tracks seen fewer times are out of vocabulary
    max_vocab: int = 500_000       # cap on vocabulary (most popular tracks)
    batch_size: int = 256
    epochs: int = 5
    lr: float = 1e-3
    n_neg: int = 2048              # shared negatives per batch (sampled softmax)
    target: str = "future"         # "next" = next song; "future" = a random later song (vl6 trick)
    device: str | None = None      # None = cuda if available
    max_hours: float = 3.0         # stop training after this wall-clock budget
    seed: int = 42


def _torch():
    import torch
    import torch.nn as nn
    return torch, nn


def build_model(n_tokens: int, c: SASRecConfig):
    torch, nn = _torch()

    class SASRec(nn.Module):
        def __init__(self):
            super().__init__()
            self.item = nn.Embedding(n_tokens, c.dim, padding_idx=0)
            self.pos = nn.Embedding(c.max_len + 1, c.dim)
            layer = nn.TransformerEncoderLayer(c.dim, c.heads, 4 * c.dim, c.dropout,
                                               batch_first=True, norm_first=True)
            self.enc = nn.TransformerEncoder(layer, c.layers, enable_nested_tensor=False)
            self.norm = nn.LayerNorm(c.dim)
            self.drop = nn.Dropout(c.dropout)
            nn.init.normal_(self.item.weight, std=0.02)

        def forward(self, seq):                       # seq: (B, L) right-padded with 0
            L = seq.size(1)
            pos = torch.arange(L, device=seq.device)
            h = self.item(seq) * math.sqrt(c.dim) + self.pos(pos)[None]
            h = self.drop(h)
            causal = torch.triu(torch.ones(L, L, dtype=torch.bool, device=seq.device), 1)
            h = self.enc(h, mask=causal, src_key_padding_mask=(seq == 0))
            return self.norm(h)

    return SASRec()


class SASRecModel:
    """Vocabulary + trained network + helpers to score playlists."""

    def __init__(self, item_lists, n_items: int, c: SASRecConfig = SASRecConfig()):
        torch, nn = _torch()
        self.c = c
        self.n_items = n_items
        self.device = c.device or ("cuda" if torch.cuda.is_available() else "cpu")
        counts = np.bincount(np.fromiter((t for l in item_lists for t in l), np.int64), minlength=n_items)
        keep = np.flatnonzero(counts >= c.min_count)
        keep = keep[np.argsort(-counts[keep], kind="stable")][:c.max_vocab]
        self.vocab = np.sort(keep)                                   # local id = position + 1
        self.g2l = np.zeros(n_items, np.int64)
        self.g2l[self.vocab] = np.arange(1, len(self.vocab) + 1)
        torch.manual_seed(c.seed)
        self.net = build_model(len(self.vocab) + 1, c).to(self.device)
        log(f"SASRec: vocabulary {len(self.vocab):,} tracks, device {self.device}")

    def _encode(self, items):
        loc = self.g2l[np.asarray(items, np.int64)]
        return loc[loc > 0]

    def fit(self, item_lists):
        torch, nn = _torch()
        c = self.c
        rng = np.random.default_rng(c.seed)
        seqs = [s[: c.max_len + 1] for s in (self._encode(l) for l in item_lists) if len(s) >= 2]
        opt = torch.optim.AdamW(self.net.parameters(), lr=c.lr, weight_decay=0.01)
        V = len(self.vocab)
        t0, deadline = time.time(), time.time() + c.max_hours * 3600
        steps_per_epoch = math.ceil(len(seqs) / c.batch_size)
        sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=c.lr, total_steps=steps_per_epoch * c.epochs)
        self.net.train()
        for ep in range(c.epochs):
            order = rng.permutation(len(seqs))
            tot, nb = 0.0, 0
            for b in range(steps_per_epoch):
                batch = [seqs[i] for i in order[b * c.batch_size:(b + 1) * c.batch_size]]
                L = max(len(s) for s in batch)
                arr = np.zeros((len(batch), L), np.int64)
                for i, s in enumerate(batch):
                    arr[i, :len(s)] = s
                inp, tgt = arr[:, :-1], arr[:, 1:].copy()
                if c.target == "future":                         # random later song instead of the next one
                    for i, s in enumerate(batch):
                        n = len(s)
                        for t in range(n - 1):
                            tgt[i, t] = s[rng.integers(t + 1, n)]
                inp_t = torch.from_numpy(inp).to(self.device)
                tgt_t = torch.from_numpy(tgt).to(self.device)
                h = self.net(inp_t)
                m = tgt_t > 0
                hp, pos = h[m], tgt_t[m]
                E = self.net.item.weight
                neg = torch.randint(1, V + 1, (c.n_neg,), device=self.device)
                lp = (hp * E[pos]).sum(-1, keepdim=True)
                ln = hp @ E[neg].T
                ln = ln.masked_fill(neg[None, :] == pos[:, None], -1e9)
                logits = torch.cat([lp, ln], 1)
                loss = nn.functional.cross_entropy(logits, torch.zeros(len(pos), dtype=torch.long, device=self.device))
                opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.net.parameters(), 1.0)
                opt.step()
                sched.step()
                tot, nb = tot + loss.item(), nb + 1
                if time.time() > deadline:
                    break
            log(f"SASRec epoch {ep + 1}/{c.epochs}: loss {tot / max(nb, 1):.4f} ({time.time() - t0:.0f}s)")
            if time.time() > deadline:
                log("SASRec: time budget reached, stopping")
                break
        self.net.eval()
        return self

    def playlist_vectors(self, seed_lists, batch_size: int = 1024):
        """Hidden state after the last seed song, one row per playlist (None if no known seeds)."""
        torch, _ = _torch()
        enc = [self._encode(s)[-self.c.max_len:] for s in seed_lists]
        H = np.zeros((len(enc), self.c.dim), np.float32)
        ok = np.array([len(e) > 0 for e in enc])
        idx = np.flatnonzero(ok)
        with torch.no_grad():
            for b in range(0, len(idx), batch_size):
                ids = idx[b:b + batch_size]
                L = max(len(enc[i]) for i in ids)
                arr = np.zeros((len(ids), L), np.int64)
                last = np.zeros(len(ids), np.int64)
                for j, i in enumerate(ids):
                    arr[j, :len(enc[i])] = enc[i]
                    last[j] = len(enc[i]) - 1
                h = self.net(torch.from_numpy(arr).to(self.device))
                H[ids] = h[torch.arange(len(ids)), torch.from_numpy(last).to(self.device)].cpu().numpy()
        return H, ok

    def item_matrix(self):
        return self.net.item.weight.detach().cpu().numpy().astype(np.float32)

    def save(self, path):
        torch, _ = _torch()
        torch.save({"state": self.net.state_dict(), "vocab": self.vocab, "config": self.c.__dict__}, path)


class SASRecGen(Generator):
    """Generator wrapper: dense scores over all tracks from the SASRec playlist vector."""
    name = "sasrec"
    positive_only = False

    def __init__(self, model: SASRecModel):
        self.m = model
        self.E = model.item_matrix()[1:]          # (V, d) without padding row
        self.H = self.ok = None

    def prepare(self, queries: list[Query]):
        self.H, self.ok = self.m.playlist_vectors([q.seeds for q in queries])

    def score(self, q: Query):
        if self.H is None or not self.ok[q.qid]:
            return None
        s = self.E @ self.H[q.qid]
        out = np.full(self.m.n_items, s.min() - 1e-3, np.float32)
        out[self.m.vocab] = s
        return out
