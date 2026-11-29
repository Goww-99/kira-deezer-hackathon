"""Does the test look like validation for album injection? (read-only, ~3-5 min)

Usage:
    python scripts/album_check.py --config configs/mac_air.yaml \
        --input outputs/exports/ranks_mac_m4pro_final_20261129-065949.parquet

Per scenario, validation (Val-A choice + Val-B) vs test: share of playlists whose seeds contain an album with
>= 2 / >= 3 seeds, and the album-mates per playlist that the v1 rule (m=3, N=12, P=5) would inject. If the
test numbers are far below validation, the rule tuned on validation does not transfer to the test.
"""

from __future__ import annotations

import argparse
import importlib.util
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from deezer_apc.config import load_settings
from deezer_apc.data.loader import load_dataset
from deezer_apc.domain.types import PLAYLIST_ID, Playlists
from deezer_apc.pipelines.blend_exports import _load
from deezer_apc.pipelines.common import fill_order, get_split, training_without

_spec = importlib.util.spec_from_file_location("inject_mates", Path(__file__).with_name("inject_mates.py"))
im = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(im)


def concentration(queries: Playlists, ids: set) -> pd.DataFrame:
    """Per scenario: playlists, share with an album of >= 2 / >= 3 seeds, mean max seeds per album."""
    rows = []
    album = CAT.album
    for i in range(len(queries)):
        if str(queries.ids[i]) not in ids:
            continue
        a = album[np.unique(queries.tracks(i))]
        a = a[a >= 0]
        top = np.unique(a, return_counts=True)[1].max() if len(a) else 0
        rows.append((str(queries.scenarios[i]), top))
    f = pd.DataFrame(rows, columns=["scenario", "max_album_seeds"])
    return f.groupby("scenario").agg(
        playlists=("max_album_seeds", "size"),
        album_ge2=("max_album_seeds", lambda x: (x >= 2).mean()),
        album_ge3=("max_album_seeds", lambda x: (x >= 3).mean()),
        mean_max=("max_album_seeds", "mean"),
    )


def injected(queries, export, pop, ids) -> pd.Series:
    """Tracks the v1 rule (3, 12, 5) injects per playlist, by scenario."""
    exp = export[export[PLAYLIST_ID].astype(str).isin(ids)]
    exported = {pid: g["item"].to_numpy() for pid, g in exp.groupby(PLAYLIST_ID)}
    pids = np.array(sorted(exported), dtype=object)
    cands = im.mates(queries, pids, exported, im.Groups(CAT.album, pop), pop, im.KEEP_PER_PLAYLIST)
    picked = im._pick(cands, (3, 12, 5))
    scen = dict(zip(np.asarray(queries.ids).astype(str), map(str, queries.scenarios), strict=True))
    per_pl = picked.groupby(PLAYLIST_ID).size().reindex(pids, fill_value=0)
    return per_pl.groupby(pd.Series(per_pl.index.astype(str)).map(scen).to_numpy()).mean()


def main(argv: list[str] | None = None) -> int:
    global CAT
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--config", required=True)
    p.add_argument("--input", required=True)
    p.add_argument("--set", dest="overrides", action="append", default=[])
    a = p.parse_args(argv)
    settings = load_settings(a.config, a.overrides)
    ds = load_dataset(settings)
    CAT = ds.catalog
    frozen = get_split(settings, ds)
    split = frozen.split
    pop_val = np.bincount(training_without(ds, split).items, minlength=CAT.n_items).astype(np.float32)
    pop_full = np.bincount(ds.train.items, minlength=CAT.n_items).astype(np.float32)
    val_b = split.select(split.parts == "B")
    src = _load(Path(a.input), ds, frozen, val_b, fill_order(pop_val, CAT), set())
    val_ids = set(src.choice_ids) | set(val_b.queries.ids.astype(str))
    test_ids = {str(i) for i, s in zip(ds.test.ids, ds.test.scenarios, strict=True) if str(s) != "other"}
    cv = concentration(split.queries, val_ids)
    ct = concentration(ds.test, test_ids)
    cv["inject_per_pl"] = injected(split.queries, src.val, pop_val, val_ids)
    ct["inject_per_pl"] = injected(ds.test, src.test, pop_full, test_ids)
    table = cv.add_prefix("val_").join(ct.add_prefix("test_"))
    cols = [
        f"{p}_{c}"
        for c in ("playlists", "album_ge2", "album_ge3", "mean_max", "inject_per_pl")
        for p in ("val", "test")
    ]
    pd.set_option("display.width", 200)
    print(table[cols].round(3).to_string())
    return 0


CAT = None

if __name__ == "__main__":
    sys.exit(main())
