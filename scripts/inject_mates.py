"""Inject album / artist mates of the seeds that the export never ranked (new candidates, no retraining).

Usage (run machine, ~5-15 min):
    python scripts/inject_mates.py --config configs/mac_air.yaml \
        --input outputs/exports/ranks_mac_m4pro_final_20261129-065949.parquet

Why: 61% of hidden tracks are not in the candidate pool. No generator produces tracks by *album*, and the
artist generator keeps only each artist's 50 most popular tracks, while ``album_count`` is a top ranker
feature. So album-mates of the seeds outside the pool are a candidate source the rankers never saw.

1. DIAGNOSTIC (Val-A + Val-B): per scenario, the share of hidden tracks that are album / artist mates of a
   seed, and where they sit in the export (top 50 / 51-300 / not exported).
2. For each source (album, then artist on top of the chosen album rule): mates of seed groups with >= ``m``
   seeds, not seeds, not in the export's top 300, ordered by (seeds in the group desc, popularity desc).
   The first ``N`` are inserted at position ``P``. Grid over (m, N, P) on Val-A choice playlists, globally
   and per scenario (a scenario keeps the global rule unless its own beats it on Val-A). Both variants are
   reported on Val-B; the better one is written if it beats the export by ``output.champion_margin``.
Popularity for validation playlists comes from training minus the validation split (no leakage).
"""

from __future__ import annotations

import argparse
import itertools
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

from deezer_apc.candidates.blend import top_items
from deezer_apc.config import load_settings
from deezer_apc.data.loader import load_dataset
from deezer_apc.domain.types import ITEM, N_RECOMMENDATIONS, PLAYLIST_ID, Playlists
from deezer_apc.evaluation.reports import compare_reports, format_report
from deezer_apc.pipelines.blend_exports import _evaluate, _load
from deezer_apc.pipelines.common import fill_order, get_split, training_without
from deezer_apc.submission.writer import fill_predictions, write_submission

M_GRID = (1, 2, 3, 5)
N_GRID = (1, 2, 3, 5, 8, 12)
P_GRID = (5, 15, 25, 35, 45)
KEEP_PER_PLAYLIST = 20
EXPORT_TOP = 300
EVAL_TOP = 70  # export rows kept for scoring (insertions push at most 2 x max(N) rows down)
NONE = (0, 0, 0)  # "no injection"


class Groups:
    """Tracks of each group (album or artist code), sorted by popularity, for fast lookup."""

    def __init__(self, codes: np.ndarray, pop: np.ndarray) -> None:
        valid = np.flatnonzero(codes >= 0)
        order = valid[np.lexsort((-pop[valid], codes[valid]))]
        self.codes = codes
        self.members = order
        self.keys = codes[order]

    def of(self, code: int) -> np.ndarray:
        lo, hi = np.searchsorted(self.keys, [code, code + 1])
        return self.members[lo:hi]


def mates(
    queries: Playlists, ids: np.ndarray, exported: dict, groups: Groups, pop: np.ndarray, cap: int
) -> pd.DataFrame:
    """Candidate mates per playlist: ``playlist_id, item, c`` (seeds in the group), best first, ``cap``."""
    qpos = pd.Index(np.asarray(queries.ids).astype(str)).get_indexer(ids.astype(str))
    out_pid, out_item, out_c = [], [], []
    for pid, q in zip(ids, qpos, strict=True):
        if q < 0:
            continue
        seeds = np.unique(queries.tracks(q))
        g = groups.codes[seeds]
        g = g[g >= 0]
        if not len(g):
            continue
        codes, counts = np.unique(g, return_counts=True)
        excl = np.concatenate([seeds, exported.get(pid, np.zeros(0, np.int64))])
        parts = [groups.of(int(code))[: cap + len(excl)] for code in codes]
        mem = np.concatenate(parts)
        cc = np.repeat(counts, [len(x) for x in parts])
        keep = ~np.isin(mem, excl)
        mem, cc = mem[keep], cc[keep]
        best = np.lexsort((-pop[mem], -cc))[:cap]
        out_pid += [pid] * len(best)
        out_item.append(mem[best])
        out_c.append(cc[best])
    frame = pd.DataFrame(
        {
            PLAYLIST_ID: np.asarray(out_pid, dtype=object),
            ITEM: np.concatenate(out_item).astype(np.int64) if out_item else np.zeros(0, np.int64),
            "c": np.concatenate(out_c) if out_c else np.zeros(0, np.int64),
        }
    )
    frame["j"] = frame.groupby(PLAYLIST_ID, sort=False).cumcount()
    return frame


def inject(base: pd.DataFrame, cands: pd.DataFrame, rule: tuple[int, int, int], scen=None, rules=None):
    """Rows of ``base`` (score column ``s``) plus the injected candidates under ``rule`` (m, N, P).

    With ``rules`` ({scenario: rule}) and ``scen`` ({playlist_id: scenario}), each playlist uses the rule
    of its scenario.
    """
    if rules is not None:
        sc = cands[PLAYLIST_ID].map(scen)
        parts = [_pick(cands[sc == s], r) for s, r in rules.items()]
        add = pd.concat(parts, ignore_index=True) if parts else cands.iloc[:0]
    else:
        add = _pick(cands, rule)
    if not len(add):
        return base
    return pd.concat([base, add[[PLAYLIST_ID, ITEM, "s"]]], ignore_index=True)


def _pick(cands: pd.DataFrame, rule: tuple[int, int, int]) -> pd.DataFrame:
    m, n, p = rule
    if n == 0:
        return cands.iloc[:0].assign(s=np.zeros(0))
    sel = cands[cands["c"] >= m].copy()
    sel["k"] = sel.groupby(PLAYLIST_ID, sort=False).cumcount()
    sel = sel[sel["k"] < n]
    sel["s"] = -(p - 0.5) - sel["k"].to_numpy() * 1e-3
    return sel


def diagnostic(split, exp_val: pd.DataFrame, groups: dict[str, Groups]) -> str:
    """Per scenario: share of hidden tracks that are mates, and where those sit in the export."""
    q = split.queries
    rank_of = {pid: dict(zip(g[ITEM], g["rank"], strict=True)) for pid, g in exp_val.groupby(PLAYLIST_ID)}
    stats = {}
    for i in range(len(q)):
        pid = str(q.ids[i])
        if pid not in rank_of:
            continue
        seeds = np.unique(q.tracks(i))
        hidden = split.hidden(i)
        scen = str(q.scenarios[i]) if q.scenarios is not None else "all"
        st = stats.setdefault(scen, {"hidden": 0})
        st["hidden"] += len(hidden)
        ranks = rank_of[pid]
        for name, grp in groups.items():
            seed_groups = set(grp.codes[seeds][grp.codes[seeds] >= 0].tolist())
            is_mate = np.isin(grp.codes[hidden], list(seed_groups)) & (grp.codes[hidden] >= 0)
            for t in hidden[is_mate]:
                r = ranks.get(int(t), 10**9)
                key = "top50" if r < 50 else ("51-300" if r < EXPORT_TOP else "missing")
                st[f"{name}_{key}"] = st.get(f"{name}_{key}", 0) + 1
    lines = [
        f"  {'scenario':<14}{'hidden':>8}"
        + "".join(f"{n + ' ' + k:>18}" for n in groups for k in ("top50", "51-300", "missing"))
    ]
    for scen, st in sorted(stats.items()):
        h = max(st["hidden"], 1)
        lines.append(
            f"  {scen:<14}{st['hidden']:>8,}"
            + "".join(
                f"{100 * st.get(f'{n}_{k}', 0) / h:>17.2f}%"
                for n in groups
                for k in ("top50", "51-300", "missing")
            )
        )
    return (
        "share of ALL hidden tracks that are album / artist mates of a seed, by export position:\n"
        + "\n".join(lines)
    )


def grid(base, cands, split, fallback, scen_of):
    """Global best rule and per-scenario best rules (each scored on Val-A)."""
    results = {NONE: _evaluate(base, "s", split, fallback)}
    for rule in itertools.product(M_GRID, N_GRID, P_GRID):
        results[rule] = _evaluate(inject(base, cands, rule), "s", split, fallback)
    best = max(results, key=lambda r: results[r].score)
    per = {}
    for scen in results[NONE].per_scenario.index:
        own = max(results, key=lambda r: results[r].per_scenario.at[scen, "score"])
        gain = results[own].per_scenario.at[scen, "score"] - results[best].per_scenario.at[scen, "score"]
        per[str(scen)] = own if gain > 0.002 else best
    return best, per, results


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--config", required=True)
    p.add_argument("--input", required=True)
    p.add_argument("--sources", default="album,artist")
    p.add_argument("--set", dest="overrides", action="append", default=[])
    a = p.parse_args(argv)
    start = time.perf_counter()
    settings = load_settings(a.config, a.overrides)
    dataset = load_dataset(settings)
    frozen = get_split(settings, dataset)
    split = frozen.split
    cat = dataset.catalog
    pop_val = np.bincount(training_without(dataset, split).items, minlength=cat.n_items).astype(np.float32)
    pop_full = np.bincount(dataset.train.items, minlength=cat.n_items).astype(np.float32)
    fallback = fill_order(pop_val, cat)
    val_b = split.select(split.parts == "B")
    src = _load(Path(a.input), dataset, frozen, val_b, fallback, set())
    print(f"input {src.name}: Val-B {src.val_b:.4f} on its machine, {src.report.score:.4f} here", flush=True)
    sources = [s.strip() for s in a.sources.split(",") if s.strip()]
    codes = {"album": cat.album, "artist": cat.artist}
    g_val = {s: Groups(codes[s], pop_val) for s in sources}

    choice = set(src.choice_ids)
    keep_ids = choice | set(val_b.queries.ids.astype(str))
    val = src.val[src.val[PLAYLIST_ID].astype(str).isin(keep_ids)]
    print(diagnostic(split, val, g_val), flush=True)

    exported = {pid: g[ITEM].to_numpy() for pid, g in val.groupby(PLAYLIST_ID)}
    base = val[val["rank"] < EVAL_TOP].assign(s=lambda d: -d["rank"].astype(np.float64))[
        [PLAYLIST_ID, ITEM, "s"]
    ]
    ids = np.array(sorted(exported), dtype=object)
    scen_of = dict(
        zip(np.asarray(split.queries.ids).astype(str), map(str, split.queries.scenarios), strict=True)
    )
    choice_split = split.select(pd.Index(split.queries.ids.astype(str)).isin(choice))
    chosen = {}
    for s in sources:
        cands = mates(split.queries, ids, exported, g_val[s], pop_val, KEEP_PER_PLAYLIST)
        for prev in chosen.values():  # never inject a track twice
            cands = cands.merge(prev["picked"][[PLAYLIST_ID, ITEM]], how="left", indicator=True)
            cands = cands[cands["_merge"] == "left_only"].drop(columns="_merge")
            cands["j"] = cands.groupby(PLAYLIST_ID, sort=False).cumcount()
        a_base = base[base[PLAYLIST_ID].astype(str).isin(choice)]
        a_cands = cands[cands[PLAYLIST_ID].astype(str).isin(choice)]
        t0 = time.perf_counter()
        best, per, results = grid(a_base, a_cands, choice_split, fallback, scen_of)
        print(
            f"\n{s}: {len(cands):,} candidate mates; Val-A base {results[NONE].score:.4f} -> "
            f"global {best} (m, N, P) {results[best].score:.4f}; per scenario {per} "
            f"({time.perf_counter() - t0:.0f}s)"
        )
        top5 = sorted(results.items(), key=lambda kv: -kv[1].score)[:5]
        print("  top-5 global rules on Val-A: " + ", ".join(f"{r} {v.score:.4f}" for r, v in top5))
        b_glob = inject(base, cands, best)
        b_per = inject(base, cands, best, scen_of, per)
        reports = {
            "before": _evaluate(base, "s", val_b, fallback),
            "global": _evaluate(b_glob, "s", val_b, fallback),
            "per scenario": _evaluate(b_per, "s", val_b, fallback),
        }
        print(f"Val-B after {s}:\n" + compare_reports(reports))
        mode = "per scenario" if reports["per scenario"].score > reports["global"].score else "global"
        if reports[mode].score <= reports["before"].score:
            print(f"  {s}: no Val-B gain -> not used")
            continue
        picked = (
            _pick(cands, best)
            if mode == "global"
            else inject(cands.iloc[:0].assign(s=0.0), cands, best, scen_of, per)
        )
        chosen[s] = {"rule": best, "per": per if mode == "per scenario" else None, "picked": picked}
        base = b_per if mode == "per scenario" else b_glob

    final = _evaluate(base, "s", val_b, fallback)
    print("\n" + format_report(final, "Injection on Val-B"))
    gain = final.score - src.report.score
    margin = settings.output.champion_margin
    print(f"rules used: { {k: (v['rule'], v['per']) for k, v in chosen.items()} }")
    if gain < margin or not chosen:
        print(
            f"\nVERDICT: NOT better ({gain:+.4f} on Val-B; margin {margin}) -> keep the export's submission"
        )
        print(f"Elapsed {time.perf_counter() - start:.0f}s")
        return 0

    test = src.test
    t_exported = {pid: g[ITEM].to_numpy() for pid, g in test.groupby(PLAYLIST_ID)}
    t_base = test[test["rank"] < EVAL_TOP].assign(s=lambda d: -d["rank"].astype(np.float64))[
        [PLAYLIST_ID, ITEM, "s"]
    ]
    t_ids = np.array(sorted(t_exported), dtype=object)
    t_scen = dict(
        zip(np.asarray(dataset.test.ids).astype(str), map(str, dataset.test.scenarios), strict=True)
    )
    done = None
    for s, rule in chosen.items():
        cands = mates(
            dataset.test, t_ids, t_exported, Groups(codes[s], pop_full), pop_full, KEEP_PER_PLAYLIST
        )
        if done is not None:
            cands = cands.merge(done, how="left", indicator=True)
            cands = cands[cands["_merge"] == "left_only"].drop(columns="_merge")
        before = len(t_base)
        t_base = (
            inject(t_base, cands, rule["rule"], t_scen, rule["per"])
            if rule["per"]
            else inject(t_base, cands, rule["rule"])
        )
        added = t_base.iloc[before:][[PLAYLIST_ID, ITEM]]
        done = added if done is None else pd.concat([done, added], ignore_index=True)
        print(f"test: {s} injected {len(added):,} tracks")
    top = top_items(t_base, "s", dataset.test.ids, N_RECOMMENDATIONS)
    preds = fill_predictions(top, dataset.test, fill_order(pop_full, cat))
    out = Path(settings.output.submissions_dir) / f"submission_inject_{time.strftime('%Y%m%d-%H%M%S')}.csv"
    check = write_submission(out, dataset.test, preds, cat.song_ids, settings.output.include_controls)
    print(f"\nVERDICT: NEW BEST {final.score:.4f} ({gain:+.4f} vs export) -> submit {check.path}")
    print(f"submission: {check.rows:,} rows | {check.evaluated_playlists:,} evaluated playlists")
    print(f"Elapsed {time.perf_counter() - start:.0f}s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
