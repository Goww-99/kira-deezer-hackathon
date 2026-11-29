"""Recall-battle plugins: each file ``scripts/recall_plugins/<name>.py`` is one contender.

PLUGIN CONTRACT (every plugin module defines):

    NAME: str                      # short unique name (= file name)
    GRID: list[dict]               # 1-12 parameter settings tried on Val-A ({} allowed)
    def apply(frame: pd.DataFrame, ctx: Ctx, params: dict) -> pd.DataFrame

``frame``: the current ranking, columns ``playlist_id`` (str), ``item`` (int64 catalogue index), ``s`` (float,
higher = better). About 300 rows per playlist (FINAL B export + album injection), seeds already excluded.
Return the same three columns. A plugin may re-score rows, add NEW rows (new candidates) or drop rows.
The harness then removes seeds, de-duplicates (playlist_id, item) keeping the max ``s``, scores the top 50.
Never use hidden tracks / labels: only ``frame``, ``ctx`` and ``params``.
Speed: <= ~60 s for 7,500 playlists (vectorised numpy, or a loop over playlists with numpy inside).
"""

from __future__ import annotations

import importlib.util
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import scipy.sparse as sp

from deezer_apc.data.catalog import Catalog
from deezer_apc.domain.scenarios import is_ordered
from deezer_apc.domain.types import Playlists


@dataclass
class Ctx:
    """Everything a plugin may use. No labels.

    queries: the scored playlists (validation queries or test input); ``queries.tracks(i)`` = seeds in order.
    fit: training playlists that never contain the scored playlists (``fit.tracks(j)`` in playlist order).
    X / Xc: (len(fit), n_items) binary CSR / CSC of ``fit``.
    pop: (n_items,) float32, number of ``fit`` playlists containing each track.
    catalog: ``catalog.album`` / ``catalog.artist`` int32 codes (-1 = missing);
        ``catalog.popularity_score`` in [0, 1].
    vectors(index) -> (len(index), d) float32 L2-normalised collaborative embeddings (zero rows if missing).
    scen: playlist_id -> scenario string
        (title_only, title_1, first5, first10, title_10, title_25rand, other).
    qpos: playlist_id -> row in ``queries``.
    """

    queries: Playlists
    fit: Playlists
    X: sp.csr_matrix
    Xc: sp.csc_matrix
    pop: np.ndarray
    catalog: Catalog
    vectors: Callable[[np.ndarray], np.ndarray]
    scen: dict = field(default_factory=dict)
    qpos: dict = field(default_factory=dict)

    def seeds(self, pid: str) -> np.ndarray:
        """Seeds of a playlist in the given order (int32, may be empty)."""
        q = self.qpos.get(str(pid), -1)
        return self.queries.tracks(q) if q >= 0 else np.zeros(0, np.int32)

    def title(self, pid: str) -> str:
        """Normalised title ('' when none)."""
        q = self.qpos.get(str(pid), -1)
        return str(self.queries.titles[q]) if q >= 0 else ""

    def ordered(self, pid: str) -> bool:
        """True when the seeds are the first tracks in playlist order (not title_25rand)."""
        s = self.scen.get(str(pid))
        return s is not None and is_ordered(s)


def build_ctx(queries: Playlists, fit: Playlists, catalog: Catalog, vectors) -> Ctx:
    """Ctx from the scored playlists, the fit playlists, the catalogue and the vectors function."""
    n = catalog.n_items
    data = np.ones(len(fit.items), np.float32)
    X = sp.csr_matrix((data, fit.items, fit.offsets), shape=(len(fit), n))
    ids = np.asarray(queries.ids).astype(str)
    scen = dict(zip(ids, map(str, queries.scenarios), strict=True)) if queries.scenarios is not None else {}
    return Ctx(
        queries=queries,
        fit=fit,
        X=X,
        Xc=X.tocsc(),
        pop=np.bincount(fit.items, minlength=n).astype(np.float32),
        catalog=catalog,
        vectors=vectors,
        scen=scen,
        qpos={pid: i for i, pid in enumerate(ids)},
    )


def load_plugins(only: list[str] | None = None) -> list:
    """Every plugin module ``recall_plugins.<name>`` (files not starting with ``_``), sorted by name."""
    mods = []
    for path in sorted(Path(__file__).parent.glob("*.py")):
        if path.name.startswith("_") or (only and path.stem not in only):
            continue
        try:
            mods.append(importlib.import_module(f"{__name__}.{path.stem}"))
        except Exception as exc:  # a broken contender must not stop the battle
            print(f"recall_plugins: skipping {path.stem} (import failed: {exc!r})")
    return mods
