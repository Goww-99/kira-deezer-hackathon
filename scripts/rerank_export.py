"""Post-hoc rerank of a level-5 rank export with two signals the rankers do not see (no retraining).

Usage (run machine, ~10-20 min):
    python scripts/rerank_export.py --config configs/mac_m4pro.yaml \
        --input outputs/exports/ranks_mac_m4pro_final_20261129-065949.parquet

Signals, for each playlist's top ``--k`` exported tracks:

``nb_max``   best near-duplicate: max over training playlists that contain the candidate of
             (seeds shared with the query / number of seeds). A training playlist sharing 9 of 10 seeds is a
             much stronger vote than many one-seed matches; user-kNN only sees a weighted sum.
``nb_vote``  sharp neighbour vote: sum of share**P over neighbours containing the candidate / sum of share**P.
``prf``      pseudo-relevance feedback: mean collaborative cosine of the candidate to the export's own top 10
             (itself excluded). Works for title_only too (no seeds needed).

Score = -rank / 50 + sum_j w_j * z_j (z = within-playlist z-score). Weights: coordinate ascent on the
Val-A choice playlists of the export (never trained on by the rankers). Measured on Val-B. Neighbours of
validation playlists come from training minus the validation split (no leakage); test playlists use the
full training set.
A submission is written only if Val-B beats the export's own Val-B by ``output.champion_margin``.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp

from deezer_apc.candidates.blend import top_items
from deezer_apc.config import load_settings
from deezer_apc.data.loader import load_dataset
from deezer_apc.domain.types import ITEM, N_RECOMMENDATIONS, PLAYLIST_ID, Playlists
from deezer_apc.evaluation.reports import compare_reports, format_report
from deezer_apc.pipelines.blend_exports import _evaluate, _load
from deezer_apc.pipelines.common import fill_order, get_split, training_without
from deezer_apc.submission.writer import fill_predictions, write_submission

SIGNALS = ("nb_max", "nb_vote", "prf")
GRID = (0.0, 0.05, 0.1, 0.2, 0.3, 0.5, 0.8)
PRF_TOP = 10
POWER = 4.0
EPS = 1e-9


def _csr(playlists: Playlists, n_items: int) -> tuple[sp.csr_matrix, sp.csc_matrix]:
    data = np.ones(len(playlists.items), np.float32)
    X = sp.csr_matrix((data, playlists.items, playlists.offsets), shape=(len(playlists), n_items))
    return X, X.tocsc()


def add_signals(
    rows: pd.DataFrame,
    queries: Playlists,
    X: sp.csr_matrix,
    Xc: sp.csc_matrix,
    vectors,
    cap: int,
) -> pd.DataFrame:
    """Add :data:`SIGNALS` to ``rows`` (playlist_id, item, rank; one playlist's rows contiguous, rank order).

    ``vectors(index) -> (len(index), d)`` L2-normalised collaborative vectors (zero rows when missing).
    """
    rows = rows.sort_values([PLAYLIST_ID, "rank"], kind="stable").reset_index(drop=True)
    pid = rows[PLAYLIST_ID].astype(str).to_numpy()
    items = rows[ITEM].to_numpy()
    starts = np.flatnonzero(np.r_[True, pid[1:] != pid[:-1]])
    ends = np.r_[starts[1:], len(rows)]
    qpos = pd.Index(np.asarray(queries.ids).astype(str)).get_indexer(pid[starts])
    out = {s: np.zeros(len(rows), np.float32) for s in SIGNALS}
    t0 = time.perf_counter()
    for n, (s, e, q) in enumerate(zip(starts, ends, qpos, strict=True)):
        cand = items[s:e]
        V = vectors(cand)
        top = V[: min(PRF_TOP, len(cand))]
        sims = V @ top.T
        m = top.shape[0]
        sims[np.arange(m), np.arange(m)] = np.nan
        with np.errstate(invalid="ignore"):
            out["prf"][s:e] = np.nan_to_num(np.nanmean(sims, axis=1)) if m > 1 else 0.0
        seeds = np.unique(queries.tracks(q)) if q >= 0 else np.zeros(0, np.int32)
        if len(seeds):
            r, ov = np.unique(Xc[:, seeds].indices, return_counts=True)
            if len(seeds) >= 2:
                keep = ov >= 2
                r, ov = r[keep], ov[keep]
            if len(r) > cap:
                best = np.argpartition(-ov, cap)[:cap]
                r, ov = r[best], ov[best]
            if len(r):
                share = (ov / len(seeds)).astype(np.float32)
                M = X[r][:, cand]
                out["nb_max"][s:e] = M.multiply(share[:, None]).max(axis=0).toarray().ravel()
                w = share**POWER
                out["nb_vote"][s:e] = (M.T @ w) / (w.sum() + EPS)
        if n and n % 2000 == 0:
            print(f"  signals: {n:,}/{len(starts):,} playlists ({time.perf_counter() - t0:.0f}s)", flush=True)
    for name, values in out.items():
        rows[name] = values
    codes = pd.factorize(pid)[0]
    for name in SIGNALS:
        v = rows[name].to_numpy(np.float64)
        cnt = np.bincount(codes)
        mean = np.bincount(codes, weights=v) / cnt
        std = np.sqrt(np.maximum(np.bincount(codes, weights=v * v) / cnt - mean**2, 0.0))
        rows[f"z_{name}"] = np.where(std[codes] > EPS, (v - mean[codes]) / (std[codes] + EPS), 0.0)
    return rows


def score(rows: pd.DataFrame, w: dict[str, float]) -> np.ndarray:
    """``-rank / 50 + sum w_j z_j`` (higher = better)."""
    out = -rows["rank"].to_numpy(np.float64) / N_RECOMMENDATIONS
    for name, weight in w.items():
        if weight:
            out = out + weight * rows[f"z_{name}"].to_numpy()
    return out


def choose(rows: pd.DataFrame, split, fallback, rounds: int = 2) -> tuple[dict, float, list]:
    """Coordinate ascent over :data:`GRID` per signal, starting from all-zero (= the export itself)."""
    w = dict.fromkeys(SIGNALS, 0.0)
    log = []

    def evaluate(cand: dict) -> float:
        rows["_s"] = score(rows, cand)
        return _evaluate(rows, "_s", split, fallback).score

    best = evaluate(w)
    log.append((dict(w), best))
    for _ in range(rounds):
        for name in SIGNALS:
            for g in GRID:
                trial = {**w, name: g}
                if trial == w:
                    continue
                val = evaluate(trial)
                log.append((trial, val))
                if val > best + 1e-6:
                    best, w = val, trial
    return w, best, log


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--config", required=True)
    p.add_argument("--input", required=True, help="outputs/exports/ranks_*.parquet")
    p.add_argument("--k", type=int, default=150, help="exported ranks reranked per playlist")
    p.add_argument("--cap", type=int, default=20000, help="max neighbour playlists per query")
    p.add_argument("--set", dest="overrides", action="append", default=[])
    a = p.parse_args(argv)
    start = time.perf_counter()
    settings = load_settings(a.config, a.overrides)
    dataset = load_dataset(settings)
    frozen = get_split(settings, dataset)
    split = frozen.split
    fit_val = training_without(dataset, split)
    fallback = fill_order(np.bincount(fit_val.items, minlength=dataset.catalog.n_items), dataset.catalog)
    val_b = split.select(split.parts == "B")
    src = _load(Path(a.input), dataset, frozen, val_b, fallback, set())
    print(f"input {src.name}: Val-B {src.val_b:.4f} on its machine, {src.report.score:.4f} here", flush=True)
    vectors = dataset.collab.vectors

    choice = set(src.choice_ids)
    val = src.val[src.val["rank"] < a.k]
    val = val[val[PLAYLIST_ID].astype(str).isin(choice | set(val_b.queries.ids.astype(str)))]
    X, Xc = _csr(fit_val, dataset.catalog.n_items)
    print(f"validation signals: {val[PLAYLIST_ID].nunique():,} playlists", flush=True)
    val = add_signals(val, split.queries, X, Xc, vectors, a.cap)
    del X, Xc

    choice_split = split.select(pd.Index(split.queries.ids.astype(str)).isin(choice))
    choice_rows = val[val[PLAYLIST_ID].astype(str).isin(choice)].copy()
    w, best, log = choose(choice_rows, choice_split, fallback)
    base_a = log[0][1]
    print(f"Val-A choice ({len(choice):,} playlists): base {base_a:.4f} -> {best:.4f} with {w}")
    for trial, v in log:
        print(f"    {trial}  {v:.4f}")

    reports = {}
    val["_base"] = score(val, dict.fromkeys(SIGNALS, 0.0))
    val["_new"] = score(val, w)
    reports["export"] = _evaluate(val, "_base", val_b, fallback)
    reports["rerank"] = _evaluate(val, "_new", val_b, fallback)
    print("\nVal-B comparison:\n" + compare_reports(reports))
    print(format_report(reports["rerank"], "Rerank on Val-B"))
    gain = reports["rerank"].score - reports["export"].score
    margin = settings.output.champion_margin
    if gain < margin or not any(w.values()):
        print(
            f"\nVERDICT: NOT better ({gain:+.4f} on Val-B; margin {margin}) -> keep the export's submission"
        )
        print(f"Elapsed {time.perf_counter() - start:.0f}s")
        return 0

    test = src.test[src.test["rank"] < a.k]
    X, Xc = _csr(dataset.train, dataset.catalog.n_items)
    print(f"\ntest signals: {test[PLAYLIST_ID].nunique():,} playlists", flush=True)
    test = add_signals(test, dataset.test, X, Xc, vectors, a.cap)
    test["_new"] = score(test, w)
    pop_full = np.bincount(dataset.train.items, minlength=dataset.catalog.n_items)
    top = top_items(test, "_new", dataset.test.ids, N_RECOMMENDATIONS)
    preds = fill_predictions(top, dataset.test, fill_order(pop_full, dataset.catalog))
    out = Path(settings.output.submissions_dir) / f"submission_rerank_{time.strftime('%Y%m%d-%H%M%S')}.csv"
    check = write_submission(
        out, dataset.test, preds, dataset.catalog.song_ids, settings.output.include_controls
    )
    print(f"\nVERDICT: NEW BEST {reports['rerank'].score:.4f} ({gain:+.4f} vs export) -> submit {check.path}")
    print(f"submission: {check.rows:,} rows | {check.evaluated_playlists:,} evaluated playlists")
    print(f"Elapsed {time.perf_counter() - start:.0f}s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
