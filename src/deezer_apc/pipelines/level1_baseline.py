"""Level 1 baseline: popularity + exact title + co-occurrence, z-score blend -> ``submission_1``.

Weights come from ``level1.weights``; with ``level1.tune_weights: true`` they are also tuned per scenario on
Val-A (the better of fixed / tuned on Val-B is used). See :mod:`deezer_apc.pipelines.blend_level`.
"""

from __future__ import annotations

from deezer_apc.config import Settings
from deezer_apc.pipelines.blend_level import LevelResult, LevelSpec, run_level

Level1Result = LevelResult


def level1_spec(settings: Settings) -> LevelSpec:
    """Level 1 configuration from the settings."""
    s = settings.level1
    return LevelSpec(1, "1_baseline", list(s.generators), s.weights, s.tune_weights)


def run_level1(settings: Settings) -> LevelResult:
    """Run level 1 end to end (validation score + test submission)."""
    return run_level(settings, level1_spec(settings))
