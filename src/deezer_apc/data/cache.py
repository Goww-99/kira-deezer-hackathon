"""Save / load artefacts under ``data/cache/<profile>/`` as parquet, npz or json (portable, no pickle).

Dataset cache layout (``<cache_dir>/<profile>/dataset/``):

=====================  ==========================================================================
``manifest.json``      fingerprint (raw files + data settings) and :class:`LoadStats`
``catalog.parquet``    ``song_id, artist, album, popularity_rank`` (see :mod:`deezer_apc.data.catalog`)
``collab.npz``         ``codes, factor, has, scale`` (see :mod:`deezer_apc.data.embeddings`)
``audio.npz``          same, only if audio was loaded
``<split>.npz``        playlists ``offsets, items, n_raw_tracks, has_title`` (split = train / test)
``<split>.parquet``    playlists ``playlist_id, title_raw, title, scenario`` (scenario only for test)
=====================  ==========================================================================

Validation split layout (``<cache_dir>/<profile>/validation/``): ``manifest.json`` (n_val, seed, hash of the
training ids), ``queries.npz`` / ``queries.parquet`` (playlists layout above, seeds as items),
``hidden.npz`` (``offsets, items``), ``parts.parquet`` (``playlist_id, part``).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from deezer_apc.data.catalog import Catalog
from deezer_apc.data.dataset import Dataset, LoadStats, titles_or_none
from deezer_apc.data.embeddings import Embeddings
from deezer_apc.domain.scenarios import Scenario
from deezer_apc.domain.types import Playlists, ValidationSplit

FORMAT_VERSION = 3
"""Bump when the cached format or the loading logic changes, to invalidate old caches."""
DATASET_DIR = "dataset"
SPLIT_DIR = "validation"
MANIFEST = "manifest.json"
META_KEY = b"deezer_apc"


def save_json(obj: Any, path: str | Path) -> None:
    """Write JSON (UTF-8, indented)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False), encoding="utf-8")


def load_json(path: str | Path) -> Any:
    """Read JSON written by :func:`save_json`."""
    return json.loads(Path(path).read_text(encoding="utf-8"))


def save_text(text: str, path: str | Path) -> None:
    """Write a UTF-8 text file (e.g. a LightGBM model dump)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def save_frame(frame: pd.DataFrame, path: str | Path) -> None:
    """Write a DataFrame to parquet."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(path, index=False)


def load_frame(path: str | Path) -> pd.DataFrame:
    """Read a parquet file written by :func:`save_frame`."""
    return pd.read_parquet(path)


def save_frame_with_meta(frame: pd.DataFrame, meta: dict[str, Any], path: str | Path) -> None:
    """Write a DataFrame to zstd parquet with a JSON dict in the file metadata (key ``deezer_apc``)."""
    import pyarrow as pa
    import pyarrow.parquet as pq

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    table = pa.Table.from_pandas(frame, preserve_index=False)
    extra = {META_KEY: json.dumps(meta).encode("utf-8")}
    table = table.replace_schema_metadata({**(table.schema.metadata or {}), **extra})
    pq.write_table(table, path, compression="zstd")


def load_frame_with_meta(path: str | Path) -> tuple[pd.DataFrame, dict[str, Any] | None]:
    """Read a file written by :func:`save_frame_with_meta`: ``(frame, meta)``; ``meta`` is None if absent."""
    import pyarrow.parquet as pq

    table = pq.read_table(path)
    raw = (table.schema.metadata or {}).get(META_KEY)
    return table.to_pandas(), (json.loads(raw) if raw is not None else None)


def save_arrays(arrays: dict[str, np.ndarray], path: str | Path) -> None:
    """Write numeric arrays to an uncompressed ``.npz`` (no object arrays)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, **arrays)


def load_arrays(path: str | Path) -> dict[str, np.ndarray]:
    """Read a ``.npz`` written by :func:`save_arrays` (pickle disabled)."""
    with np.load(path, allow_pickle=False) as data:
        return {k: data[k] for k in data.files}


def write_dataset_cache(folder: Path, dataset: Dataset, fingerprint: dict[str, Any]) -> None:
    """Write a :class:`Dataset`; the manifest is written last so a partial write is never reused."""
    folder.mkdir(parents=True, exist_ok=True)
    (folder / MANIFEST).unlink(missing_ok=True)
    save_frame(dataset.catalog.to_frame(), folder / "catalog.parquet")
    save_arrays(dataset.collab.to_arrays(), folder / "collab.npz")
    (folder / "audio.npz").unlink(missing_ok=True)
    if dataset.audio is not None:
        save_arrays(dataset.audio.to_arrays(), folder / "audio.npz")
    _save_playlists(folder, "train", dataset.train)
    _save_playlists(folder, "test", dataset.test)
    save_json({"fingerprint": fingerprint, "stats": dataset.stats.to_dict()}, folder / MANIFEST)


def read_dataset_cache(folder: Path, fingerprint: dict[str, Any]) -> Dataset | None:
    """Return the cached dataset if its fingerprint matches, else ``None``."""
    manifest_path = folder / MANIFEST
    if not manifest_path.exists():
        return None
    manifest = load_json(manifest_path)
    if manifest.get("fingerprint") != json.loads(json.dumps(fingerprint)):
        return None
    audio_path = folder / "audio.npz"
    return Dataset(
        catalog=Catalog.from_frame(load_frame(folder / "catalog.parquet")),
        train=_load_playlists(folder, "train"),
        test=_load_playlists(folder, "test"),
        collab=Embeddings.from_arrays(load_arrays(folder / "collab.npz")),
        audio=Embeddings.from_arrays(load_arrays(audio_path)) if audio_path.exists() else None,
        stats=LoadStats(**manifest["stats"]),
    )


def _save_playlists(folder: Path, name: str, p: Playlists) -> None:
    save_arrays(
        {"offsets": p.offsets, "items": p.items, "n_raw_tracks": p.n_raw_tracks, "has_title": p.has_title},
        folder / f"{name}.npz",
    )
    frame = pd.DataFrame({"playlist_id": p.ids, "title_raw": p.titles_raw, "title": p.titles})
    if p.scenarios is not None:
        frame["scenario"] = [str(s) for s in p.scenarios]
    save_frame(frame, folder / f"{name}.parquet")


def _load_playlists(folder: Path, name: str) -> Playlists:
    arrays = load_arrays(folder / f"{name}.npz")
    frame = load_frame(folder / f"{name}.parquet")
    titles_raw = titles_or_none(frame["title_raw"])
    scenarios = None
    if "scenario" in frame:
        scenarios = np.array([Scenario(s) for s in frame["scenario"]], dtype=object)
    return Playlists(
        ids=frame["playlist_id"].astype(object).to_numpy(),
        titles_raw=titles_raw,
        titles=frame["title"].astype(object).to_numpy(),
        has_title=arrays["has_title"],
        offsets=arrays["offsets"],
        items=arrays["items"],
        n_raw_tracks=arrays["n_raw_tracks"],
        scenarios=scenarios,
    )


def save_split(folder: Path, split: ValidationSplit, manifest: dict[str, Any]) -> None:
    """Write a validation split (manifest last, so a partial write is never reused)."""
    folder.mkdir(parents=True, exist_ok=True)
    (folder / MANIFEST).unlink(missing_ok=True)
    _save_playlists(folder, "queries", split.queries)
    save_arrays({"offsets": split.hidden_offsets, "items": split.hidden_items}, folder / "hidden.npz")
    save_frame(
        pd.DataFrame({"playlist_id": split.queries.ids, "part": split.parts}), folder / "parts.parquet"
    )
    save_json(manifest, folder / MANIFEST)


def load_split(folder: Path) -> tuple[ValidationSplit, dict[str, Any]] | None:
    """Return ``(split, manifest)`` if a complete split exists in ``folder``, else ``None``."""
    if not (folder / MANIFEST).exists():
        return None
    hidden = load_arrays(folder / "hidden.npz")
    parts = load_frame(folder / "parts.parquet")["part"].astype(object).to_numpy()
    split = ValidationSplit(_load_playlists(folder, "queries"), hidden["offsets"], hidden["items"], parts)
    return split, load_json(folder / MANIFEST)
