"""Quantised embeddings: kept as int8 codes, dequantised and L2-normalised on demand.

Organisers' scheme: ``scale = max|x| / 127``, ``codes = round(x / scale)``; reconstruct with
``vector = codes * scale``. An all-zero vector has scale 0.

Memory: the real catalogue has ~8.25 million tracks with 128-dim embeddings: 4.2 GB as float32 but 1 GB as
int8. Because ``codes * scale / ||codes * scale|| = codes / ||codes||``, the L2-normalised vector is
``codes * factor`` with ``factor = 1 / ||codes||`` per track, so we keep ``codes`` (int8) and ``factor`` and
materialise float32 rows only when a model asks for them (:meth:`Embeddings.vectors`). The scale is kept as a
feature (``emb_scale`` / ``aud_scale``): after normalisation it is the only magnitude information left.

Artefact ``<name>.npz``: ``codes`` (n, d) int8 (zero rows where missing), ``factor`` (n,) float32,
``has`` (n,) bool, ``scale`` (n,) float32 (0 where missing).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pyarrow as pa

from deezer_apc.logging_utils import get_logger

log = get_logger(__name__)
QUANT_MAX = 127
"""Largest absolute int8 code of the organisers' quantisation."""
CHUNK_ROWS = 1_000_000
"""Rows processed at once when converting, to bound temporary memory (~0.5 GB for d = 128)."""


@dataclass(frozen=True, eq=False)
class Embeddings:
    """Per-track embeddings aligned on the catalogue index.

    Attributes:
        codes: (n, d) int8 quantised codes; zero rows where ``has`` is False.
        factor: (n,) float32, ``1 / ||codes||`` (0 where missing): normalised vector = codes * factor.
        has: (n,) bool, True when the track has a non-zero embedding.
        scale: (n,) float32 quantisation scale (0 where missing).
    """

    codes: np.ndarray
    factor: np.ndarray
    has: np.ndarray
    scale: np.ndarray

    @property
    def dim(self) -> int:
        """Embedding dimension."""
        return self.codes.shape[1]

    def __len__(self) -> int:
        return len(self.codes)

    def vectors(self, index: np.ndarray | None = None) -> np.ndarray:
        """L2-normalised float32 vectors of rows ``index`` (all rows if ``None``: large on real data)."""
        if index is None:
            return self.codes.astype(np.float32) * self.factor[:, None]
        return self.codes[index].astype(np.float32) * self.factor[index, None]

    def to_arrays(self) -> dict[str, np.ndarray]:
        """Arrays for ``np.savez``."""
        return {"codes": self.codes, "factor": self.factor, "has": self.has, "scale": self.scale}

    @classmethod
    def from_arrays(cls, arrays: dict[str, np.ndarray]) -> Embeddings:
        """Inverse of :meth:`to_arrays`."""
        return cls(arrays["codes"], arrays["factor"], arrays["has"], arrays["scale"])


def dequantise(codes: np.ndarray, scale: np.ndarray) -> np.ndarray:
    """Reconstruct raw vectors: ``codes * scale`` row-wise (e.g. code 64 with scale 0.02 -> 1.28)."""
    return codes.astype(np.float32) * np.asarray(scale, np.float32)[:, None]


def l2_normalise(vectors: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Row-wise L2 normalisation; zero rows stay zero. Returns ``(normalised, norms)``."""
    norms = np.linalg.norm(vectors, axis=1)
    safe = np.where(norms > 0, norms, 1.0).astype(np.float32)
    return (vectors / safe[:, None]).astype(np.float32), norms.astype(np.float32)


def from_codes(codes: np.ndarray, valid: np.ndarray, scale: np.ndarray) -> Embeddings:
    """Build :class:`Embeddings` from int8 codes, a validity mask and scales (invalid rows are zeroed)."""
    codes = np.asarray(codes, np.int8)
    scale = np.nan_to_num(np.asarray(scale, np.float32))
    norms = np.zeros(len(codes), np.float32)
    for start in range(0, len(codes), CHUNK_ROWS):
        block = codes[start : start + CHUNK_ROWS].astype(np.float32)
        norms[start : start + CHUNK_ROWS] = np.sqrt((block * block).sum(axis=1))
    has = np.asarray(valid, bool) & (norms > 0) & (scale > 0)
    codes[~has] = 0
    factor = np.where(has, 1.0 / np.where(norms > 0, norms, 1.0), 0).astype(np.float32)
    return Embeddings(codes, factor, has, np.where(has, scale, 0).astype(np.float32))


def from_arrow(lists: pa.Array | pa.ChunkedArray, scales: pa.Array | pa.ChunkedArray) -> Embeddings:
    """Convert an Arrow ``list<int8>`` column and its scale column (vectorised, bounded memory).

    Rows that are null, or whose length differs from the most common length, are treated as missing
    (a warning reports how many had an unexpected length).
    """
    lists = _combine(lists)
    scale = _combine(scales).to_numpy(zero_copy_only=False).astype(np.float32)
    n = len(lists)
    lengths = lists.value_lengths().fill_null(0).to_numpy(zero_copy_only=False)
    present = lengths > 0
    if not present.any():
        return from_codes(np.zeros((n, 0), np.int8), np.zeros(n, bool), np.zeros(n, np.float32))
    dim = int(np.bincount(lengths[present]).argmax())
    valid = lengths == dim
    bad = int((present & ~valid).sum())
    if bad:
        log.warning("%d embeddings have a length different from %d: treated as missing", bad, dim)
    offsets = lists.offsets.to_numpy()[:-1].astype(np.int64)
    values = lists.values.fill_null(0).to_numpy(zero_copy_only=False).astype(np.int8, copy=False)
    codes = np.zeros((n, dim), np.int8)
    rows = np.flatnonzero(valid)
    starts = offsets[rows]
    if len(rows) and np.array_equal(starts, starts[0] + np.arange(len(rows), dtype=np.int64) * dim):
        codes[rows] = values[starts[0] : starts[0] + len(rows) * dim].reshape(
            -1, dim
        )  # contiguous: no gather
    else:
        for b in range(0, len(rows), CHUNK_ROWS):
            r = rows[b : b + CHUNK_ROWS]
            codes[r] = values[offsets[r, None] + np.arange(dim)]
    return from_codes(codes, valid, scale)


def quantise(vectors: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Organisers' scheme: ``scale = max|x| / 127``, ``codes = round(x / scale)``; zero rows -> scale 0."""
    scale = np.abs(vectors).max(axis=1) / QUANT_MAX if vectors.size else np.zeros(len(vectors))
    safe = np.where(scale > 0, scale, 1.0)
    codes = np.clip(np.rint(vectors / safe[:, None]), -QUANT_MAX, QUANT_MAX).astype(np.int8)
    return codes, scale.astype(np.float32)


def fit_projection(sample: np.ndarray, dim: int) -> np.ndarray:
    """(d_in, dim) projection onto the top principal directions of ``sample`` (uncentred PCA via SVD).

    Uncentred keeps the shared dominant direction, so cosine similarities are preserved; centre the projected
    vectors later (e.g. in audio kNN) if that direction should be ignored.
    """
    if dim >= sample.shape[1]:
        return np.eye(sample.shape[1], dtype=np.float32)
    _, _, vt = np.linalg.svd(sample.astype(np.float32), full_matrices=False)
    return vt[:dim].T.astype(np.float32)


def project(emb: Embeddings, projection: np.ndarray, mean: np.ndarray | None = None) -> Embeddings:
    """Project normalised vectors (minus ``mean`` if given) with ``projection``; re-quantise to int8.

    With ``mean`` (``data.audio_center``) the shared dominant direction is removed *before* the int8 step, so
    the informative part keeps far more quantisation levels (see ``audio-study``). The original scale is kept.
    """
    vectors = emb.vectors()
    if mean is not None:
        vectors = vectors - np.asarray(mean, np.float32)
    codes, _ = quantise(vectors @ projection)
    projected = from_codes(codes, emb.has.copy(), np.where(emb.has, 1.0, 0.0).astype(np.float32))
    return Embeddings(projected.codes, projected.factor, projected.has, np.where(projected.has, emb.scale, 0))


def empty(n_items: int, dim: int) -> Embeddings:
    """``n_items`` missing embeddings of dimension ``dim`` (zero codes, ``has`` False)."""
    return Embeddings(
        np.zeros((n_items, dim), np.int8),
        np.zeros(n_items, np.float32),
        np.zeros(n_items, bool),
        np.zeros(n_items, np.float32),
    )


def scatter(emb: Embeddings, index: np.ndarray, n_items: int) -> Embeddings:
    """Place embeddings of rows ``index`` into a full-size table of ``n_items`` rows (others missing)."""
    arrays = empty(n_items, emb.dim).to_arrays()
    for name, values in emb.to_arrays().items():
        arrays[name][index] = values
    return Embeddings.from_arrays(arrays)


def _combine(arr: pa.Array | pa.ChunkedArray) -> pa.Array:
    if isinstance(arr, pa.ChunkedArray):
        if arr.num_chunks == 1:
            return arr.chunk(0)
        if pa.types.is_list(arr.type):  # > 2^31 values in total would overflow 32-bit list offsets
            arr = arr.cast(pa.large_list(arr.type.value_type))
        return arr.combine_chunks()
    return arr
