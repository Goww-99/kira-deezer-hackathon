"""Dequantise int8 embeddings, L2-normalise them and keep the per-track scale.

Organisers' scheme: ``scale = max|x| / 127``, ``codes = round(x / scale)``; reconstruct with
``vector = codes * scale``. An all-zero vector has scale 0. After L2 normalisation the scale is the only
magnitude information left, so it is kept as a feature (``emb_scale`` / ``aud_scale``).

Artefact ``<name>.npz``: ``vectors`` (n, d) float32 L2-normalised (zero rows where missing), ``has`` (n,)
bool, ``scale`` (n,) float32 (0 where missing).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pyarrow as pa

from deezer_apc.logging_utils import get_logger

log = get_logger(__name__)


@dataclass(frozen=True, eq=False)
class Embeddings:
    """Per-track embedding matrix aligned on the catalogue index.

    Attributes:
        vectors: (n, d) float32, L2-normalised; zero rows where ``has`` is False.
        has: (n,) bool, True when the track has a non-zero embedding.
        scale: (n,) float32 quantisation scale (0 where missing).
    """

    vectors: np.ndarray
    has: np.ndarray
    scale: np.ndarray

    @property
    def dim(self) -> int:
        """Embedding dimension."""
        return self.vectors.shape[1]

    def to_arrays(self) -> dict[str, np.ndarray]:
        """Arrays for ``np.savez``."""
        return {"vectors": self.vectors, "has": self.has, "scale": self.scale}

    @classmethod
    def from_arrays(cls, arrays: dict[str, np.ndarray]) -> Embeddings:
        """Inverse of :meth:`to_arrays`."""
        return cls(arrays["vectors"], arrays["has"], arrays["scale"])


def dequantise(codes: np.ndarray, scale: np.ndarray) -> np.ndarray:
    """Reconstruct vectors: ``codes * scale`` row-wise.

    Args:
        codes: (n, d) integer codes in [-127, 127].
        scale: (n,) float scales.

    Returns:
        (n, d) float32 vectors (e.g. code 64 with scale 0.02 -> 1.28).
    """
    return codes.astype(np.float32) * np.asarray(scale, np.float32)[:, None]


def l2_normalise(vectors: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Row-wise L2 normalisation; zero rows stay zero. Returns ``(normalised, norms)``."""
    norms = np.linalg.norm(vectors, axis=1)
    safe = np.where(norms > 0, norms, 1.0).astype(np.float32)
    return (vectors / safe[:, None]).astype(np.float32), norms.astype(np.float32)


def from_codes(codes: np.ndarray, valid: np.ndarray, scale: np.ndarray) -> Embeddings:
    """Build :class:`Embeddings` from dense codes, a validity mask and scales (invalid rows -> zero)."""
    scale = np.where(valid, np.nan_to_num(np.asarray(scale, np.float32)), 0).astype(np.float32)
    vectors, norms = l2_normalise(dequantise(codes, scale))
    has = valid & (norms > 0)
    vectors[~has] = 0
    return Embeddings(vectors, has, np.where(has, scale, 0).astype(np.float32))


def from_arrow(lists: pa.Array | pa.ChunkedArray, scales: pa.Array | pa.ChunkedArray) -> Embeddings:
    """Vectorised conversion of an Arrow ``list<int8>`` column and its scale column.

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
    offsets = lists.offsets.to_numpy()[:-1]
    values = lists.values.fill_null(0).to_numpy(zero_copy_only=False)
    codes = np.zeros((n, dim), np.int8)
    rows = np.flatnonzero(valid)
    codes[rows] = values[offsets[rows, None] + np.arange(dim)]
    return from_codes(codes, valid, scale)


def scatter(emb: Embeddings, index: np.ndarray, n_items: int) -> Embeddings:
    """Place embeddings of rows ``index`` into a full-size table of ``n_items`` rows (others missing)."""
    vectors = np.zeros((n_items, emb.dim), np.float32)
    has = np.zeros(n_items, bool)
    scale = np.zeros(n_items, np.float32)
    vectors[index], has[index], scale[index] = emb.vectors, emb.has, emb.scale
    return Embeddings(vectors, has, scale)


def _combine(arr: pa.Array | pa.ChunkedArray) -> pa.Array:
    if isinstance(arr, pa.ChunkedArray):
        return arr.combine_chunks() if arr.num_chunks != 1 else arr.chunk(0)
    return arr
