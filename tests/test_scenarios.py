import numpy as np
import pytest

from deezer_apc.domain.scenarios import (
    EVALUATED_SCENARIOS,
    TEST_MIX,
    Scenario,
    is_ordered,
    mix_weights,
    scenario_of,
)
from deezer_apc.domain.types import Query


@pytest.mark.parametrize(
    ("has_title", "n_tracks", "expected"),
    [
        (True, 0, Scenario.TITLE_ONLY),
        (True, 1, Scenario.TITLE_1),
        (False, 5, Scenario.FIRST5),
        (False, 10, Scenario.FIRST10),
        (True, 10, Scenario.TITLE_10),
        (True, 25, Scenario.TITLE_25RAND),
        (False, 0, Scenario.OTHER),
        (True, 3, Scenario.OTHER),
        (True, 7, Scenario.OTHER),
        (True, 5, Scenario.OTHER),
        (False, 25, Scenario.OTHER),
    ],
)
def test_scenario_detection(has_title: bool, n_tracks: int, expected: Scenario) -> None:
    assert scenario_of(has_title, n_tracks) is expected


def test_test_mix_matches_handover() -> None:
    assert sum(s.test_count for s in TEST_MIX) == 7000
    assert len(EVALUATED_SCENARIOS) == 6 and Scenario.OTHER not in EVALUATED_SCENARIOS
    weights = mix_weights()
    assert weights[Scenario.TITLE_10] == pytest.approx(0.5)
    assert sum(weights.values()) == pytest.approx(1.0)


def test_scenario_values_are_strings() -> None:
    assert Scenario.TITLE_25RAND == "title_25rand"
    assert f"{Scenario.FIRST5}" == "first5"


def test_only_random_scenario_is_unordered() -> None:
    assert not is_ordered(Scenario.TITLE_25RAND)
    assert is_ordered(Scenario.TITLE_10)
    assert Query(0, np.array([1, 2]), "x", Scenario.FIRST5).ordered
    assert not Query(0, np.array([1, 2]), "x", Scenario.TITLE_25RAND).ordered
