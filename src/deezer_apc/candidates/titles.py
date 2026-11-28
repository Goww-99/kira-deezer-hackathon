"""Title generators.

* :class:`TitleExactGenerator` (level 1): training playlists with exactly the same normalised title vote
  for their tracks. Score = count / (playlists with that title + ``title_smoothing``), so a title seen once
  does not dominate a title seen a thousand times.
* :class:`TitleEncoderGenerator` (level 2): the ``title_k`` training titles most similar in meaning
  (multilingual sentence model if ``sentence-transformers`` is installed and ``title_model`` is set,
  else character n-gram TF-IDF) vote with weight ``similarity ** title_sim_power`` for their
  ``title_track_cap`` most
  frequent tracks.
"""

from __future__ import annotations

import numpy as np
import scipy.sparse as sp

from deezer_apc.candidates.base import GeneratorBase, SparseScores
from deezer_apc.candidates.context import Context
from deezer_apc.config import CandidateSettings
from deezer_apc.domain.types import Query
from deezer_apc.logging_utils import get_logger

log = get_logger(__name__)
ENCODE_CHUNK = 256
"""Query titles compared to all training titles at once (bounds the similarity matrix)."""
ENCODE_BATCH = 512
"""Titles per sentence-transformers forward pass."""
TFIDF_NGRAMS = (2, 4)
"""Character n-gram range of the TF-IDF fallback."""
TFIDF_MIN_DF_FROM = 5000
"""Use min_df = 2 for TF-IDF when there are at least this many training titles."""


class TitleExactGenerator(GeneratorBase):
    """Smoothed frequency of each track among training playlists with the same normalised title."""

    name = "title"
    positive_only = True
    static = False

    def __init__(self, ctx: Context, smoothing: float) -> None:
        self.ctx = ctx
        self.smoothing = smoothing

    def score(self, query: Query) -> SparseScores | None:
        """``None`` when the playlist has no title or the title never appears in training."""
        row = self.ctx.title_index.get(query.title) if query.title else None
        if row is None:
            return None
        counts = self.ctx.title_counts
        start, end = counts.indptr[row], counts.indptr[row + 1]
        values = counts.data[start:end] / (self.ctx.title_size[row] + self.smoothing)
        return SparseScores(counts.indices[start:end].astype(np.int64), values.astype(np.float32))


class TitleEncoderGenerator(GeneratorBase):
    """Similar-title voting with a multilingual encoder (TF-IDF fallback)."""

    name = "title_enc"
    positive_only = True
    static = False

    def __init__(self, ctx: Context, settings: CandidateSettings) -> None:
        self.ctx, self.settings = ctx, settings
        titles = ctx.title_list or ["_"]
        self.model, self.kind = _load_model(settings.title_model), "tfidf"
        if self.model is not None:
            self.kind = "sentence-transformers"
            self.matrix = self._encode(titles)
        else:
            from sklearn.feature_extraction.text import TfidfVectorizer

            min_df = 2 if len(titles) >= TFIDF_MIN_DF_FROM else 1
            self.vectorizer = TfidfVectorizer(analyzer="char_wb", ngram_range=TFIDF_NGRAMS, min_df=min_df)
            self.matrix = self.vectorizer.fit_transform(titles).astype(np.float32).tocsr()
        self.tracks = _trim_rows(ctx, settings.title_track_cap, settings.title_smoothing)
        self.neighbours: dict[str, tuple[np.ndarray, np.ndarray]] = {}
        log.info("title encoder: %s over %s training titles", self.kind, f"{len(titles):,}")

    def _encode(self, texts: list[str]):
        if self.model is not None:
            return self.model.encode(
                texts, batch_size=ENCODE_BATCH, normalize_embeddings=True, show_progress_bar=False
            )
        return self.vectorizer.transform(texts).astype(np.float32)

    def prepare(self, queries: list[Query]) -> None:
        """Find the similar training titles of every distinct query title, in chunks."""
        new = sorted({q.title for q in queries if q.title and q.title not in self.neighbours})
        k = min(self.settings.title_k, self.matrix.shape[0])
        for start in range(0, len(new), ENCODE_CHUNK):
            chunk = new[start : start + ENCODE_CHUNK]
            sims = self.matrix @ self._encode(chunk).T
            sims = sims.toarray() if sp.issparse(sims) else np.asarray(sims)
            for j, title in enumerate(chunk):
                col = sims[:, j]
                top = np.argpartition(-col, k - 1)[:k]
                top = top[col[top] >= self.settings.title_min_sim]
                self.neighbours[title] = (top, col[top].astype(np.float32))

    def score(self, query: Query) -> SparseScores | None:
        """``None`` without title or without a similar enough training title."""
        if not query.title:
            return None
        if query.title not in self.neighbours:
            self.prepare([query])
        top, sims = self.neighbours[query.title]
        if len(top) == 0:
            return None
        sub = self.tracks[top]
        values = sub.data * np.repeat(sims**self.settings.title_sim_power, np.diff(sub.indptr))
        indices, inverse = np.unique(sub.indices, return_inverse=True)
        return SparseScores(indices.astype(np.int64), np.bincount(inverse, weights=values).astype(np.float32))


def _load_model(name: str | None):
    """Sentence-transformers model, or ``None`` (not configured, not installed, or not downloadable)."""
    if not name:
        return None
    try:
        from sentence_transformers import SentenceTransformer

        return SentenceTransformer(name)
    except Exception as exc:  # missing package, no internet, ...
        log.warning("title encoder: falling back to TF-IDF (%s: %s)", type(exc).__name__, exc)
        return None


def _trim_rows(ctx: Context, cap: int, smoothing: float) -> sp.csr_matrix:
    """Title x track frequencies keeping each title's ``cap`` most frequent tracks."""
    counts = ctx.title_counts
    lengths = np.diff(counts.indptr)
    keep = np.ones(counts.nnz, bool)
    for r in np.flatnonzero(lengths > cap):  # only the (few) very common titles need trimming
        a, b = counts.indptr[r], counts.indptr[r + 1]
        mask = np.zeros(b - a, bool)
        mask[np.argpartition(-counts.data[a:b], cap - 1)[:cap]] = True
        keep[a:b] = mask
    rows = np.repeat(np.arange(counts.shape[0]), lengths)[keep]
    values = counts.data[keep] / (ctx.title_size[rows] + smoothing)
    trimmed = sp.csr_matrix((values.astype(np.float32), (rows, counts.indices[keep])), shape=counts.shape)
    trimmed.sort_indices()
    return trimmed
