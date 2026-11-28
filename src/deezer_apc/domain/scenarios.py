"""The six test scenarios, the test mix and scenario detection. Pure Python, no I/O."""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum


class Scenario(StrEnum):
    """Scenario key of a playlist (value = string used in frames and reports)."""

    TITLE_ONLY = "title_only"
    TITLE_1 = "title_1"
    FIRST5 = "first5"
    FIRST10 = "first10"
    TITLE_10 = "title_10"
    TITLE_25RAND = "title_25rand"
    OTHER = "other"  # anything else (e.g. provenance control playlists): predicted, never analysed


@dataclass(frozen=True)
class ScenarioSpec:
    """How a scenario cuts a playlist and how often it appears in the test."""

    scenario: Scenario
    n_seeds: int
    has_title: bool
    random_seeds: bool  # True = seeds chosen at random positions (order not informative)
    test_count: int


TEST_MIX: tuple[ScenarioSpec, ...] = (
    ScenarioSpec(Scenario.TITLE_ONLY, 0, True, False, 702),
    ScenarioSpec(Scenario.TITLE_1, 1, True, False, 682),
    ScenarioSpec(Scenario.FIRST5, 5, False, False, 710),
    ScenarioSpec(Scenario.FIRST10, 10, False, False, 722),
    ScenarioSpec(Scenario.TITLE_10, 10, True, False, 3500),
    ScenarioSpec(Scenario.TITLE_25RAND, 25, True, True, 684),
)
"""The six evaluated scenarios with their test counts (7,000 playlists in total)."""

SPEC_BY_SCENARIO: dict[Scenario, ScenarioSpec] = {s.scenario: s for s in TEST_MIX}
EVALUATED_SCENARIOS: tuple[Scenario, ...] = tuple(s.scenario for s in TEST_MIX)


def scenario_of(has_title: bool, n_tracks: int) -> Scenario:
    """Detect the scenario of a test playlist from its clues.

    Args:
        has_title: whether the raw title is present (decide on the raw title, not the normalised one,
            so titles made only of emoji or non-Latin script still count).
        n_tracks: number of provided tracks.

    Returns:
        The matching :class:`Scenario`, or ``Scenario.OTHER`` for unexpected combinations.
    """
    if n_tracks == 0 and has_title:
        return Scenario.TITLE_ONLY
    if n_tracks == 1 and has_title:
        return Scenario.TITLE_1
    if n_tracks == 5 and not has_title:
        return Scenario.FIRST5
    if n_tracks == 10:
        return Scenario.TITLE_10 if has_title else Scenario.FIRST10
    if n_tracks == 25 and has_title:
        return Scenario.TITLE_25RAND
    return Scenario.OTHER


def is_ordered(scenario: Scenario) -> bool:
    """True when seeds are the first tracks in playlist order (recency weighting makes sense)."""
    spec = SPEC_BY_SCENARIO.get(scenario)
    return spec is not None and not spec.random_seeds


def mix_weights() -> dict[Scenario, float]:
    """Share of each evaluated scenario in the test set (sums to 1)."""
    total = sum(s.test_count for s in TEST_MIX)
    return {s.scenario: s.test_count / total for s in TEST_MIX}
