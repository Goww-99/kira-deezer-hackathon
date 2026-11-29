"""Load train, test, metadata and audio embeddings with DuckDB.

Design choices (HANDOVER §6 corrections 2, 3, 6):

* Training playlists are **sampled inside DuckDB** (``ORDER BY md5(seed:playlist_id) LIMIT n``): exact size,
  deterministic across machines, and the full training set never reaches Python memory.
* ``song_id`` strings are mapped to catalogue indices **inside DuckDB** (unnest + join), and playlists come
  back as flat arrays (CSR), not one Python list per playlist.
* Artist / album codes come from ``artist_id`` / ``album_id``; embedding scales are kept.
* The test scenario is detected from the raw title and the raw number of tracks (before dropping tracks
  that are unknown to the metadata), exactly as the organisers cut the playlists. Rows from a test file
  whose name contains ``control`` (``playlists_test_input-controls-v1.parquet``) are provenance controls:
  scenario ``other``, predicted but never evaluated.
* Artist / album codes are computed in DuckDB, so the ~8 million id strings never become Python objects.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import duckdb
import numpy as np
import pandas as pd
import pyarrow as pa

from deezer_apc.config import Settings
from deezer_apc.data import cache, embeddings
from deezer_apc.data.catalog import MISSING_CODE, UNRANKED, catalog_from_columns
from deezer_apc.data.dataset import Dataset, LoadStats, titles_or_none
from deezer_apc.data.schema import AUDIO, METADATA, TEST, TRAIN, dataset_files
from deezer_apc.domain.scenarios import Scenario, scenario_of
from deezer_apc.domain.text import has_title, normalise_title
from deezer_apc.domain.types import Playlists
from deezer_apc.logging_utils import get_logger, timed

log = get_logger(__name__)


def load_dataset(settings: Settings, use_cache: bool = True) -> Dataset:
    """Load the dataset for a profile, from ``<cache_dir>/dataset/`` when the cache is still valid.

    The cache is invalidated automatically when the raw files or the relevant settings change.
    """
    fingerprint = dataset_fingerprint(settings)
    folder = settings.cache_dir / cache.DATASET_DIR
    if use_cache:
        cached = cache.read_dataset_cache(folder, fingerprint)
        if cached is not None:
            log.info("dataset loaded from cache %s", folder)
            return cached
    dataset = read_raw_dataset(settings)
    cache.write_dataset_cache(folder, dataset, fingerprint)
    return dataset


def dataset_fingerprint(settings: Settings) -> dict[str, Any]:
    """What the cached dataset depends on: raw file names / sizes / mtimes and the data settings."""
    raw = Path(settings.data.raw_dir)
    files = []
    for spec in (TRAIN, TEST, METADATA, AUDIO):
        for path in dataset_files(raw, spec):
            stat = path.stat()
            files.append([path.relative_to(raw).as_posix(), stat.st_size, stat.st_mtime_ns])
    d = settings.data
    return {
        "format": cache.FORMAT_VERSION,
        "files": files,
        "train_sample": d.train_sample,
        "seed": settings.seed,
        "use_audio": d.use_audio,
        "restrict_catalog": d.restrict_catalog,
        "audio_dim": d.audio_dim if d.use_audio else None,
        "audio_fit_rows": d.audio_fit_rows if d.use_audio else None,
        **(
            {"audio_center": True} if d.use_audio and d.audio_center else {}
        ),  # absent = old caches stay valid
        "min_playlist_tracks": d.min_playlist_tracks,
    }


def read_raw_dataset(settings: Settings) -> Dataset:
    """Read and map all raw files (no cache)."""
    raw = Path(settings.data.raw_dir)
    con = _connect(settings)
    try:
        with timed(log, "select playlists"):
            n_train_files = _create_playlist_table(con, "train_sel", dataset_files(raw, TRAIN), settings)
            _create_playlist_table(con, "test_sel", dataset_files(raw, TEST), None, keep_source=True)
        with timed(log, "build catalogue"):
            n_meta, n_dup = _create_catalog_table(con, dataset_files(raw, METADATA), settings)
            catalog = _read_catalog(con)
            table = _to_arrow(con.sql("SELECT emb, emb_scale FROM catalog ORDER BY idx"))
            collab = embeddings.from_arrow(table["emb"], table["emb_scale"])
        with timed(log, "map playlists"):
            train, train_occ, train_known = _read_playlists(con, "train_sel", test=False)
            test, test_occ, test_known = _read_playlists(con, "test_sel", test=True)
            keep = train.lengths >= settings.data.min_playlist_tracks
            n_short = int((~keep).sum())
            train = train.select(keep)
        audio, n_audio, n_audio_matched = None, 0, 0
        audio_files = dataset_files(raw, AUDIO)
        if settings.data.use_audio and audio_files:
            with timed(log, "audio embeddings"):
                audio, n_audio, n_audio_matched = _read_audio(con, audio_files, catalog.n_items, settings)
    finally:
        con.close()
    stats = LoadStats(
        n_metadata_rows=n_meta,
        n_metadata_duplicates=n_dup,
        n_catalog=catalog.n_items,
        n_train_in_files=n_train_files,
        n_train_selected=len(train) + n_short,
        n_train_dropped_short=n_short,
        train_track_occurrences=train_occ,
        train_track_occurrences_known=train_known,
        n_test_rows=len(test),
        test_track_occurrences=test_occ,
        test_track_occurrences_known=test_known,
        n_audio_rows=n_audio,
        n_audio_matched=n_audio_matched,
    )
    log.info(
        "train %s | test %s | catalogue %s tracks | emb dim %d | audio %s",
        f"{len(train):,}",
        f"{len(test):,}",
        f"{catalog.n_items:,}",
        collab.dim,
        "no" if audio is None else f"dim {audio.dim}",
    )
    return Dataset(catalog, train, test, collab, audio, stats)


def read_audio_for(settings: Settings, song_ids: np.ndarray) -> embeddings.Embeddings:
    """Raw (unprojected) audio embeddings of ``song_ids``, rows aligned (``has`` False if absent)."""
    import pandas as pd

    files = dataset_files(Path(settings.data.raw_dir), AUDIO)
    wanted = pd.DataFrame({"song_id": np.asarray(song_ids).astype(str), "pos": np.arange(len(song_ids))})
    con = _connect(settings)
    try:
        con.register("wanted", wanted)
        table = _to_arrow(
            con.sql(
                f"""SELECT w.pos, a.audio_embedding AS e, CAST(a.audio_embedding_scale AS FLOAT) AS s
                    FROM {_source(files)} a JOIN wanted w ON CAST(a.song_id AS VARCHAR) = w.song_id
                    QUALIFY row_number() OVER (PARTITION BY w.pos) = 1"""
            )
        )
    finally:
        con.close()
    part = embeddings.from_arrow(table["e"], table["s"])
    return embeddings.scatter(part, table["pos"].to_numpy().astype(np.int64), len(song_ids))


def _connect(settings: Settings) -> duckdb.DuckDBPyConnection:
    con = duckdb.connect()
    if settings.data.duckdb_memory_limit:
        con.execute(f"SET memory_limit = '{_quote(settings.data.duckdb_memory_limit)}'")
    if settings.data.duckdb_threads:
        con.execute(f"SET threads = {int(settings.data.duckdb_threads)}")
    return con


def _quote(text: str) -> str:
    return text.replace("'", "''")


def _source(files: list[Path], filename: bool = False) -> str:
    if not files:
        raise FileNotFoundError("no parquet files found (run validate-data for details)")
    paths = ", ".join(f"'{_quote(p.as_posix())}'" for p in files)
    return f"read_parquet([{paths}]{', filename = true' if filename else ''})"


def _to_arrow(relation: duckdb.DuckDBPyRelation) -> pa.Table:
    for method in ("to_arrow_table", "fetch_arrow_table", "arrow"):  # newest API first
        if hasattr(relation, method):
            result = getattr(relation, method)()
            return result if isinstance(result, pa.Table) else result.read_all()
    raise RuntimeError("this DuckDB version cannot export Arrow tables")  # pragma: no cover


def _create_playlist_table(
    con: duckdb.DuckDBPyConnection,
    name: str,
    files: list[Path],
    settings: Settings | None,
    keep_source: bool = False,
) -> int:
    """Create table ``name(row, playlist_id, title, tracks, source_file)``; returns rows in the files."""
    src = _source(files, filename=keep_source)
    source = "CAST(filename AS VARCHAR)" if keep_source else "NULL::VARCHAR"
    n_in_files = con.sql(f"SELECT count(*) FROM {src} WHERE playlist_id IS NOT NULL").fetchall()[0][0]
    sample = ""
    if settings is not None and settings.data.train_sample:
        seed = _quote(str(settings.seed))
        sample = (
            f"ORDER BY md5('{seed}:' || CAST(playlist_id AS VARCHAR)) LIMIT {int(settings.data.train_sample)}"
        )
    con.execute(
        f"""CREATE TEMP TABLE {name} AS
        SELECT row_number() OVER (ORDER BY playlist_id) - 1 AS row, playlist_id, title, tracks, source_file
        FROM (SELECT CAST(playlist_id AS VARCHAR) AS playlist_id, CAST(title AS VARCHAR) AS title,
                     CAST(tracks AS VARCHAR[]) AS tracks, {source} AS source_file
              FROM {src} WHERE playlist_id IS NOT NULL {sample})"""
    )
    return int(n_in_files)


def _create_catalog_table(
    con: duckdb.DuckDBPyConnection, files: list[Path], settings: Settings
) -> tuple[int, int]:
    """Create ``catalog(idx, song_id, ...)`` sorted by song_id; returns (metadata rows, duplicate ids)."""
    src = _source(files)
    n_rows, n_unique = con.sql(f"SELECT count(*), count(DISTINCT song_id) FROM {src}").fetchall()[0]
    restrict = ""
    if settings.data.restrict_catalog:
        restrict = """WHERE song_id IN (SELECT unnest(tracks) FROM train_sel
                                        UNION SELECT unnest(tracks) FROM test_sel)"""
    con.execute(
        f"""CREATE TEMP TABLE catalog AS
        SELECT row_number() OVER (ORDER BY song_id) - 1 AS idx, * FROM (
            SELECT CAST(song_id AS VARCHAR) AS song_id, CAST(artist_id AS VARCHAR) AS artist_id,
                   CAST(album_id AS VARCHAR) AS album_id, CAST(popularity_rank AS BIGINT) AS popularity_rank,
                   collaborative_embedding AS emb, CAST(collaborative_embedding_scale AS FLOAT) AS emb_scale
            FROM {src} WHERE song_id IS NOT NULL
            QUALIFY row_number() OVER (PARTITION BY song_id ORDER BY popularity_rank DESC NULLS LAST) = 1
        ) {restrict}"""
    )
    if n_rows != n_unique:
        log.warning("metadata has %d duplicate song_id rows (first kept)", n_rows - n_unique)
    return int(n_rows), int(n_rows - n_unique)


def _read_catalog(con: duckdb.DuckDBPyConnection):
    """Catalogue arrays in index order; artist / album codes = dense rank of the id (-1 if missing)."""
    cols = con.sql(
        f"""SELECT song_id,
                  CASE WHEN artist_id IS NULL THEN {MISSING_CODE}
                       ELSE dense_rank() OVER (ORDER BY artist_id) - 1 END AS artist,
                  CASE WHEN album_id IS NULL THEN {MISSING_CODE}
                       ELSE dense_rank() OVER (ORDER BY album_id) - 1 END AS album,
                  coalesce(popularity_rank, {UNRANKED}) AS popularity_rank
           FROM catalog ORDER BY idx"""
    ).fetchnumpy()
    return catalog_from_columns(
        np.asarray(cols["song_id"], dtype=object), cols["artist"], cols["album"], cols["popularity_rank"]
    )


def _read_playlists(con: duckdb.DuckDBPyConnection, name: str, test: bool) -> tuple[Playlists, int, int]:
    """Read playlist rows and mapped tracks; returns (playlists, raw occurrences, known occurrences)."""
    meta = con.sql(
        f"SELECT playlist_id, title, coalesce(len(tracks), 0) AS n_raw, source_file FROM {name} ORDER BY row"
    ).df()
    unnested = f"""SELECT row, unnest(tracks) AS song_id, generate_subscripts(tracks, 1) AS pos
                   FROM {name} WHERE tracks IS NOT NULL"""
    mapped = f"SELECT s.row, s.pos, c.idx AS item FROM ({unnested}) s JOIN catalog c USING (song_id)"
    known = con.sql(f"SELECT count(*) FROM ({mapped})").fetchall()[0][0]
    arrays = con.sql(
        f"""SELECT row, item FROM ({mapped})
            QUALIFY row_number() OVER (PARTITION BY row, item ORDER BY pos) = 1
            ORDER BY row, pos"""
    ).fetchnumpy()
    n = len(meta)
    rows = np.asarray(arrays["row"], np.int64)
    offsets = np.zeros(n + 1, np.int64)
    np.cumsum(np.bincount(rows, minlength=n), out=offsets[1:])
    titles_raw = titles_or_none(meta["title"])
    flags = np.array([has_title(t) for t in titles_raw], bool)
    n_raw = meta["n_raw"].to_numpy(np.int32)
    playlists = Playlists(
        ids=meta["playlist_id"].astype(object).to_numpy(),
        titles_raw=titles_raw,
        titles=np.array([normalise_title(t) for t in titles_raw], dtype=object),
        has_title=flags,
        offsets=offsets,
        items=np.asarray(arrays["item"], np.int32),
        n_raw_tracks=n_raw,
        scenarios=_scenarios(flags, n_raw, _is_control_file(meta["source_file"])) if test else None,
    )
    return playlists, int(n_raw.sum()), int(known)


def _is_control_file(paths: pd.Series) -> np.ndarray:
    """True for rows read from a file whose *name* (not folder) contains ``control``."""
    return np.array([isinstance(p, str) and "control" in Path(p).name.lower() for p in paths], bool)


def _scenarios(has_title: np.ndarray, n_raw: np.ndarray, is_control: np.ndarray) -> np.ndarray:
    scen = [
        Scenario.OTHER if c else scenario_of(bool(f), int(k))
        for f, k, c in zip(has_title, n_raw, is_control, strict=True)
    ]
    return np.array(scen, dtype=object)


def _batches(relation: duckdb.DuckDBPyRelation, rows: int):
    """Arrow record batches of a query result (bounded memory), across DuckDB versions."""
    for method in ("to_arrow_reader", "fetch_arrow_reader", "record_batch"):
        if hasattr(relation, method):
            return getattr(relation, method)(rows)
    raise RuntimeError("this DuckDB version cannot stream Arrow batches")  # pragma: no cover


def _read_audio(
    con: duckdb.DuckDBPyConnection, files: list[Path], n_items: int, settings: Settings
) -> tuple[embeddings.Embeddings, int, int]:
    """Audio embeddings aligned on the catalogue, streamed in batches and optionally PCA-projected.

    The real audio table is ~8.25M x 1024 int8 (8+ GB): it is never loaded at once. A projection to
    ``data.audio_dim`` dimensions is fitted on ``data.audio_fit_rows`` sampled tracks, then each batch is
    projected and re-quantised to int8, so the result costs ``n_items x audio_dim`` bytes.
    """
    d = settings.data
    src = _source(files)
    n_rows = con.sql(f"SELECT count(*) FROM {src}").fetchall()[0][0]
    projection, mean = None, None
    if d.audio_dim:
        sample = _to_arrow(
            con.sql(
                f"""SELECT audio_embedding AS e, CAST(audio_embedding_scale AS FLOAT) AS s FROM {src}
                    USING SAMPLE reservoir({int(d.audio_fit_rows)} ROWS) REPEATABLE ({int(settings.seed)})"""
            )
        )
        fitted = embeddings.from_arrow(sample["e"], sample["s"])
        if fitted.dim > d.audio_dim:
            vectors = fitted.vectors(np.flatnonzero(fitted.has))
            if d.audio_center:
                mean = vectors.mean(axis=0)
                vectors = vectors - mean
            projection = embeddings.fit_projection(vectors, d.audio_dim)
            log.info(
                "audio: projecting %d -> %d dims (fitted on %s tracks)",
                fitted.dim,
                d.audio_dim,
                f"{int(fitted.has.sum()):,}",
            )
    query = con.sql(
        f"""SELECT c.idx, a.audio_embedding AS e, CAST(a.audio_embedding_scale AS FLOAT) AS s
            FROM {src} a JOIN catalog c ON CAST(a.song_id AS VARCHAR) = c.song_id
            QUALIFY row_number() OVER (PARTITION BY c.idx) = 1
            ORDER BY c.idx"""
    )
    arrays: dict[str, np.ndarray] | None = None  # allocated once the dimension is known
    matched = 0
    for batch in _batches(query, int(d.audio_batch_rows)):
        part = embeddings.from_arrow(batch.column("e"), batch.column("s"))
        if projection is not None:
            part = embeddings.project(part, projection, mean)
        if arrays is None:
            arrays = embeddings.empty(n_items, part.dim).to_arrays()
        index = batch.column("idx").to_numpy().astype(np.int64)
        for name, values in part.to_arrays().items():
            arrays[name][index] = values
        matched += len(index)
    full = embeddings.Embeddings.from_arrays(arrays) if arrays else embeddings.empty(n_items, 0)
    return full, int(n_rows), matched
