"""Level 2 modern ensemble -> ``submission_2``.

Generators (``level2.generators``): popularity, exact title, title encoder, co-occurrence, item-kNN,
user-kNN, EASE, collaborative-embedding kNN, audio-embedding kNN (centred), artist. Generators whose data is
missing (e.g. audio not downloaded) are skipped. Blend weights start from ``level2.weights`` and are tuned
per scenario on Val-A; candidate pools are saved for level 3. See :mod:`deezer_apc.pipelines.blend_level`.
"""

from __future__ import annotations

from deezer_apc.config import Settings
from deezer_apc.pipelines.blend_level import LevelResult, LevelSpec, run_level


def level2_spec(settings: Settings) -> LevelSpec:
    """Level 2 configuration from the settings."""
    s = settings.level2
    return LevelSpec(2, "2_ensemble", list(s.generators), s.weights, s.tune_weights, s.save_pools)


def run_level2(settings: Settings) -> LevelResult:
    """Run level 2 end to end (validation score + test submission + saved pools)."""
    return run_level(settings, level2_spec(settings))
