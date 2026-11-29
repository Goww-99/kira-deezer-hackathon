"""Recall battle: run every plugin in scripts/recall_plugins/ on top of the current best.
Pick winners on Val-A, report Val-B, stack the winners, write a submission if the stack beats the base.

Usage (run machine, ~15-25 min):
    python scripts/recall_battle.py --config configs/mac_air.yaml \
        --input outputs/exports/ranks_mac_m4pro_final_20261129-065949.parquet

Base = FINAL B export (top 300) + album injection v3 (album 3,12,5; album_last2 2,20,0; album_last3 3,20,0),
Val-B 0.2004. A plugin that crashes is reported and skipped (the battle goes on).
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import traceback
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))

import inject_mates as im  # noqa: E402
from recall_plugins import build_ctx, load_plugins  # noqa: E402

from deezer_apc.candidates.blend import top_items  # noqa: E402
from deezer_apc.config import load_settings  # noqa: E402
from deezer_apc.data.loader import load_dataset  # noqa: E402
from deezer_apc.domain.types import ITEM, N_RECOMMENDATIONS, PLAYLIST_ID  # noqa: E402
from deezer_apc.pipelines.blend_exports import _evaluate, _load  # noqa: E402
from deezer_apc.pipelines.common import fill_order, get_split, training_without  # noqa: E402
from deezer_apc.submission.writer import fill_predictions, write_submission  # noqa: E402

FIXED = (("album", (3, 12, 5), None), ("album_last2", (2, 20, 0), 2), ("album_last3", (3, 20, 0), 3))
MAX_GRID = 12
STACK_MIN_GAIN = 0.0002  # Val-A gain for a plugin to join the stack
COLS = [PLAYLIST_ID, ITEM, "s"]


def base_frame(export: pd.DataFrame, queries, pop, catalog, fixed=FIXED) -> pd.DataFrame:
    """Export rows (s = -rank) + the fixed album injections; columns playlist_id, item, s."""
    export = export.assign(**{PLAYLIST_ID: export[PLAYLIST_ID].astype(str)})
    ids_index = pd.Index(sorted(export[PLAYLIST_ID].unique()))
    frame = im.add_key(export.assign(s=-export["rank"].astype(np.float64))[COLS], ids_index)
    ids = np.array(ids_index, dtype=object)
    prot = im.protected(export, im.EXPORT_TOP)
    done = np.zeros(0, np.int64)
    for _, rule, last in fixed:
        cands = im.mates(queries, ids, prot, im.Groups(catalog.album, pop), pop, im.KEEP_PER_PLAYLIST, last)
        cands = im.add_key(cands, ids_index)
        cands = cands[~np.isin(cands["key"].to_numpy(), done)].copy()
        picked = im._pick(cands, rule)
        frame = frame[~np.isin(frame["key"].to_numpy(), picked["key"].to_numpy())]
        frame = pd.concat([frame, picked[[*COLS, "key"]]], ignore_index=True)
        done = np.concatenate([done, picked["key"].to_numpy()])
    return frame[COLS].reset_index(drop=True)


def sanitize(out: pd.DataFrame, ctx) -> pd.DataFrame:
    """Plugin output -> valid frame: right columns/types, no seeds, one row per (playlist, item)."""
    out = out[COLS].copy()
    out[PLAYLIST_ID] = out[PLAYLIST_ID].astype(str)
    out[ITEM] = out[ITEM].astype(np.int64)
    out["s"] = out["s"].astype(np.float64).fillna(-1e9)
    pids = out[PLAYLIST_ID].to_numpy()
    uniq, inv = np.unique(pids, return_inverse=True)
    seed_keys = [
        np.int64(i) * im.KEY_BASE + ctx.seeds(p).astype(np.int64)
        for i, p in enumerate(uniq)
        if len(ctx.seeds(p))
    ]
    keys = inv.astype(np.int64) * im.KEY_BASE + out[ITEM].to_numpy()
    if seed_keys:
        out = out[~np.isin(keys, np.concatenate(seed_keys))]
    return out.sort_values("s", ascending=False, kind="stable").drop_duplicates([PLAYLIST_ID, ITEM])


def clear_caches(plugins) -> None:
    """Empty every module-level ``_*CACHE*`` dict of the plugins (keyed by id(ctx), which Python may
    reuse for the next ctx: validation structures must never be served to the test)."""
    for plug in plugins:
        for name, value in list(vars(plug).items()) if hasattr(plug, "__dict__") else []:
            if name.startswith("_") and "CACHE" in name and isinstance(value, dict):
                value.clear()


def run_plugin(plugin, frame, ctx, params):
    t0 = time.perf_counter()
    out = sanitize(plugin.apply(frame.copy(), ctx, dict(params)), ctx)
    return out, time.perf_counter() - t0


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--config", required=True)
    p.add_argument("--input", required=True)
    p.add_argument("--only", default="", help="comma-separated plugin names (default: all)")
    p.add_argument(
        "--margin", type=float, default=0.0005, help="Val-B gain over the base to write a submission"
    )
    p.add_argument("--budget", type=float, default=180.0, help="seconds per plugin on Val-A")
    p.add_argument("--no-album", action="store_true", help="base = FINAL B export only (no album injection)")
    p.add_argument(
        "--force",
        action="append",
        default=[],
        help="NAME=JSON params: skip the battle, apply these plugins in order, always write a submission",
    )
    p.add_argument("--set", dest="overrides", action="append", default=[])
    a = p.parse_args(argv)
    fixed = () if a.no_album else FIXED
    forced = [(f.split("=", 1)[0], json.loads(f.split("=", 1)[1])) for f in a.force]
    start = time.perf_counter()
    settings = load_settings(a.config, a.overrides)
    ds = load_dataset(settings)
    split = get_split(settings, ds).split
    frozen = get_split(settings, ds)
    cat = ds.catalog
    fit_val = training_without(ds, split)
    fallback = fill_order(np.bincount(fit_val.items, minlength=cat.n_items), cat)
    val_b = split.select(split.parts == "B")
    src = _load(Path(a.input), ds, frozen, val_b, fallback, set())
    choice = set(src.choice_ids)
    choice_split = split.select(pd.Index(split.queries.ids.astype(str)).isin(choice))
    b_ids = set(val_b.queries.ids.astype(str))

    ctx = build_ctx(split.queries, fit_val, cat, ds.collab.vectors)
    val = src.val[src.val[PLAYLIST_ID].astype(str).isin(choice | b_ids)]
    base = base_frame(val, split.queries, ctx.pop, cat, fixed)
    fa = base[base[PLAYLIST_ID].isin(choice)].reset_index(drop=True)
    fb = base[base[PLAYLIST_ID].isin(b_ids)].reset_index(drop=True)
    base_name = "FINAL B export only" if a.no_album else "FINAL B + album injection v3"
    ra0, rb0 = _evaluate(fa, "s", choice_split, fallback), _evaluate(fb, "s", val_b, fallback)
    print(
        f"base ({base_name}): Val-A {ra0.score:.4f} (R {ra0.recall:.4f}) | "
        f"Val-B {rb0.score:.4f} (R {rb0.recall:.4f} N {rb0.ndcg:.4f})",
        flush=True,
    )

    if forced:
        by_name = {getattr(m, "NAME", "?"): m for m in load_plugins([n for n, _ in forced])}
        plugins = [by_name[n] for n, _ in forced]
        stack = [(n, by_name[n], prm) for n, prm in forced]
        cur_b = fb
        for _name, plug, prm in stack:
            cur_b, _ = run_plugin(plug, cur_b, ctx, prm)
        rbs = _evaluate(cur_b, "s", val_b, fallback)
        print(
            f"FORCED {forced}: Val-B {rbs.score:.4f} (R {rbs.recall:.4f} N {rbs.ndcg:.4f}) | "
            f"dB {rbs.score - rb0.score:+.4f} dRecallB {rbs.recall - rb0.recall:+.4f} (written regardless)",
            flush=True,
        )
        return _write_test(a, settings, ds, src, cat, plugins, ctx, stack, fixed, rbs, rb0, start)

    plugins = load_plugins([x for x in a.only.split(",") if x] or None)
    board = []
    for plug in plugins:
        name = getattr(plug, "NAME", "?")
        try:
            best = None
            t_plug = time.perf_counter()
            for params in list(plug.GRID)[:MAX_GRID]:
                if best is not None and time.perf_counter() - t_plug > a.budget:
                    print(f"  {name}: time budget {a.budget:.0f}s reached, remaining settings skipped")
                    break
                out, secs = run_plugin(plug, fa, ctx, params)
                r = _evaluate(out, "s", choice_split, fallback)
                print(f"  {name} {params}: Val-A {r.score:.4f} (R {r.recall:.4f}) {secs:.0f}s", flush=True)
                if best is None or r.score > best[1].score:
                    best = (params, r)
            out_b, _ = run_plugin(plug, fb, ctx, best[0])
            rb = _evaluate(out_b, "s", val_b, fallback)
            board.append((name, plug, best[0], best[1], rb))
        except Exception:
            print(f"  {name}: CRASHED (skipped)\n" + traceback.format_exc(), flush=True)

    print("\nLEADERBOARD (sorted by Val-B score; deltas vs base)")
    print(f"  {'plugin':<22}{'Val-A':>8}{'dA':>9}{'Val-B':>8}{'dB':>9}{'dRecallB':>10}  params")
    for name, _, params, ra, rb in sorted(board, key=lambda t: -t[4].score):
        print(
            f"  {name:<22}{ra.score:>8.4f}{ra.score - ra0.score:>+9.4f}{rb.score:>8.4f}"
            f"{rb.score - rb0.score:>+9.4f}{rb.recall - rb0.recall:>+10.4f}  {params}"
        )

    stack, cur_a, cur_ra = [], fa, ra0
    for name, plug, params, ra, _ in sorted(board, key=lambda t: -t[3].score):
        if ra.score - ra0.score < STACK_MIN_GAIN:
            continue
        out, _ = run_plugin(plug, cur_a, ctx, params)
        r = _evaluate(out, "s", choice_split, fallback)
        if r.score > cur_ra.score + STACK_MIN_GAIN:
            stack.append((name, plug, params))
            cur_a, cur_ra = out, r
    cur_b = fb
    for _, plug, params in stack:
        cur_b, _ = run_plugin(plug, cur_b, ctx, params)
    rbs = _evaluate(cur_b, "s", val_b, fallback)
    print(
        f"\nSTACK {[n for n, _, _ in stack] or 'empty'}: Val-A {cur_ra.score:.4f} | "
        f"Val-B {rbs.score:.4f} (R {rbs.recall:.4f} N {rbs.ndcg:.4f}) | dB {rbs.score - rb0.score:+.4f} "
        f"dRecallB {rbs.recall - rb0.recall:+.4f}"
    )
    if not stack or rbs.score - rb0.score < a.margin:
        print(f"VERDICT: NOT better than the base by {a.margin} on Val-B -> keep submission_inject v3/v1")
        print(f"Elapsed {time.perf_counter() - start:.0f}s")
        return 0

    return _write_test(a, settings, ds, src, cat, plugins, ctx, stack, fixed, rbs, rb0, start)


def _write_test(a, settings, ds, src, cat, plugins, ctx, stack, fixed, rbs, rb0, start) -> int:
    """Apply the base + the stacked plugins to the test playlists and write the submission."""
    clear_caches(plugins)
    del ctx
    pop_full = np.bincount(ds.train.items, minlength=cat.n_items).astype(np.float32)
    tctx = build_ctx(ds.test, ds.train, cat, ds.collab.vectors)
    cur = base_frame(src.test, ds.test, pop_full, cat, fixed)
    for name, plug, params in stack:
        cur, secs = run_plugin(plug, cur, tctx, params)
        print(f"test: {name} applied ({secs:.0f}s)", flush=True)
    top = top_items(cur, "s", ds.test.ids, N_RECOMMENDATIONS)
    preds = fill_predictions(top, ds.test, fill_order(pop_full, cat))
    path = Path(settings.output.submissions_dir) / f"submission_battle_{time.strftime('%Y%m%d-%H%M%S')}.csv"
    check = write_submission(path, ds.test, preds, cat.song_ids, settings.output.include_controls)
    print(f"VERDICT: NEW BEST Val-B {rbs.score:.4f} ({rbs.score - rb0.score:+.4f} vs base) -> {check.path}")
    print(f"submission: {check.rows:,} rows | {check.evaluated_playlists:,} evaluated playlists")
    print(f"Elapsed {time.perf_counter() - start:.0f}s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
