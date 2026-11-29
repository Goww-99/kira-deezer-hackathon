"""``audio-study``: what the audio projection and int8 re-quantisation keep of the organisers' vectors.

The organisers ship audio as int8 codes with one scale per track (``x = codes * scale``). The pipeline then
(``data/loader.py``) L2-normalises, projects to ``data.audio_dim`` (*uncentred* PCA), re-quantises to int8
and, in audio kNN, subtracts the mean vector. Raw Deezer audio vectors share one dominant direction (random
tracks have cosine ~0.9), so after the uncentred projection that direction can dominate every vector's
largest coordinate and therefore its int8 step: the useful, centred part may be left with very few levels.

This study measures it on ``study.audio_rows`` tracks sampled among the ``candidates.emb_top`` most played
training tracks (the tracks audio kNN searches). Reference: cosine kNN on the centred full 1024-d vectors as
shipped. Per variant:

* ``overlap@k``: share of the reference's ``k`` nearest neighbours that the variant also finds;
* ``same artist@k``: share of the first neighbours by the same artist (a rough usefulness check);
* ``int8 levels``: median ratio of a track's centred coordinate spread to its int8 step (higher = finer).

Variants: ``pipeline now`` (uncentred PCA -> int8 -> centre), the same without re-quantisation (isolates the
int8 loss), and ``centred PCA -> int8`` (subtract the mean before projecting, the proposed fix). Reads audio
only; nothing in the pipeline changes.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from deezer_apc.config import Settings
from deezer_apc.data.embeddings import dequantise, fit_projection, l2_normalise, quantise
from deezer_apc.data.loader import load_dataset, read_audio_for
from deezer_apc.logging_utils import get_logger, timed

log = get_logger(__name__)
STUDY_SEED_OFFSET = 23
PAIR_SAMPLE = 20_000


@dataclass(frozen=True)
class AudioStudyResult:
    """Table per variant and the printable report."""

    table: pd.DataFrame
    median_cosine: float
    n_tracks: int
    text: str


def run_audio_study(settings: Settings) -> AudioStudyResult:
    """Sample tracks, build every variant, compare its neighbours with the full-vector reference."""
    st = settings.study
    dataset = load_dataset(settings)
    n_items = dataset.catalog.n_items
    counts = np.bincount(dataset.train.items, minlength=n_items)
    top = np.argsort(-counts, kind="stable")[: settings.candidates.emb_top]
    top = top[counts[top] > 0]
    rng = np.random.default_rng(settings.seed + STUDY_SEED_OFFSET)
    pick = rng.choice(top, size=min(st.audio_rows, len(top)), replace=False)
    with timed(log, f"read raw audio of {len(pick):,} tracks"):
        emb = read_audio_for(settings, dataset.catalog.song_ids[pick])
    keep = emb.has
    if keep.sum() <= st.k + 1:
        raise ValueError("audio-study: too few sampled tracks have an audio embedding")
    items = pick[keep]
    raw = dequantise(emb.codes[keep], emb.scale[keep])
    unit, norms = l2_normalise(raw)
    artist = dataset.catalog.artist[items]
    n = len(unit)
    q = min(st.queries, n)
    log.info("audio-study: %s tracks with audio, %s queries, dim %d", f"{n:,}", f"{q:,}", unit.shape[1])

    pairs = rng.integers(0, n, size=(min(PAIR_SAMPLE, n * n), 2))
    median_cos = float(np.median(np.einsum("ij,ij->i", unit[pairs[:, 0]], unit[pairs[:, 1]])))
    mean = unit.mean(axis=0)
    centred_full = l2_normalise(unit - mean)[0]
    reference = _neighbours(centred_full, q, st.k, st.query_chunk)
    # organisers' int8: step in unit space = scale / ||raw||; spread of the centred coordinates
    step = emb.scale[keep] / np.where(norms > 0, norms, 1.0)
    rows = [
        _row(
            "organisers' int8 (reference)",
            unit.shape[1],
            centred_full,
            reference,
            artist,
            st,
            _levels(unit - mean, step),
        )
    ]
    for dim in st.dims:
        if dim >= unit.shape[1]:
            continue
        with timed(log, f"audio-study: dim {dim}"):
            p_unc = fit_projection(unit, dim)
            proj = unit @ p_unc
            codes, scale = quantise(proj)
            now = codes.astype(np.float32)
            now_unit = l2_normalise(now)[0]
            centre_now = l2_normalise(now_unit - now_unit.mean(axis=0))[0]
            proj_c = proj - proj.mean(axis=0)
            levels_now = _levels(proj_c, np.where(scale > 0, scale, 1.0))
            rows.append(
                _row(
                    "pipeline now: uncentred PCA -> int8", dim, centre_now, reference, artist, st, levels_now
                )
            )
            float_unit = l2_normalise(proj)[0]
            rows.append(
                _row(
                    "uncentred PCA, float (no int8)",
                    dim,
                    l2_normalise(float_unit - float_unit.mean(axis=0))[0],
                    reference,
                    artist,
                    st,
                    None,
                )
            )
            p_c = fit_projection(unit - mean, dim)
            proj_fix = (unit - mean) @ p_c
            codes_fix, scale_fix = quantise(proj_fix)
            variance = float((proj_fix**2).sum() / ((unit - mean) ** 2).sum())
            rows.append(
                _row(
                    "centred PCA -> int8 (fix)",
                    dim,
                    l2_normalise(codes_fix.astype(np.float32))[0],
                    reference,
                    artist,
                    st,
                    _levels(proj_fix, np.where(scale_fix > 0, scale_fix, 1.0)),
                    variance,
                )
            )
    table = pd.DataFrame(rows)
    text = "\n".join(
        [
            f"Audio study on {n:,} tracks (sampled among the {len(top):,} most played), {q:,} queries.",
            f"Median cosine between random tracks (uncentred): {median_cos:.3f}  (1 = all identical)",
            "Reference: kNN on the centred full vectors as shipped (organisers' int8).",
            "",
            table.to_string(index=False, float_format=lambda v: f"{v:.3f}"),
            "",
            "Reading: overlap@k close to 1 = the variant finds the same neighbours as the full vectors.",
            "If 'centred PCA -> int8' beats 'pipeline now' at the same dim, the fix is worth a rebuild;",
            "compare dims to choose data.audio_dim (memory: n_tracks x dim bytes as int8).",
        ]
    )
    return AudioStudyResult(table, median_cos, n, text)


def _neighbours(vectors: np.ndarray, n_queries: int, k: int, chunk: int) -> np.ndarray:
    """(n_queries, k) indices of the most similar rows (cosine; vectors are unit or zero), self excluded."""
    out = np.empty((n_queries, k), np.int64)
    for start in range(0, n_queries, chunk):
        stop = min(start + chunk, n_queries)
        sims = vectors[start:stop] @ vectors.T
        sims[np.arange(stop - start), np.arange(start, stop)] = -np.inf
        part = np.argpartition(-sims, k, axis=1)[:, :k]
        order = np.argsort(-np.take_along_axis(sims, part, axis=1), axis=1)
        out[start:stop] = np.take_along_axis(part, order, axis=1)
    return out


def _levels(centred: np.ndarray, step: np.ndarray) -> float:
    """Median over tracks of (std of the track's centred coordinates) / (its int8 step)."""
    return float(np.median(centred.std(axis=1) / np.asarray(step, np.float32)))


def _row(name, dim, vectors, reference, artist, st, levels, variance=None) -> dict:
    found = reference if vectors is None else _neighbours(vectors, len(reference), st.k, st.query_chunk)
    overlap = np.mean([len(np.intersect1d(a, b)) / st.k for a, b in zip(found, reference, strict=True)])
    first = found[:, : st.artist_k]
    same = (artist[first] == artist[: len(found), None]) & (artist[: len(found), None] >= 0)
    return {
        "variant": name,
        "dim": dim,
        "variance kept": np.nan if variance is None else variance,
        "int8 levels": np.nan if levels is None else levels,
        f"overlap@{st.k}": float(overlap),
        f"same artist@{st.artist_k}": float(same.mean()),
    }
