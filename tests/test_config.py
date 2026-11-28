from pathlib import Path

import pytest

from deezer_apc.config import ConfigError, Settings, load_settings
from tests.conftest import CONFIG_DIR

PRESETS = ["base", "mac_m4pro", "laptop_tiny", "colab_gpu"]


@pytest.mark.parametrize("name", PRESETS)
def test_every_preset_loads(name: str) -> None:
    settings = load_settings(CONFIG_DIR / f"{name}.yaml")
    assert isinstance(settings, Settings)
    assert settings.profile == name
    assert settings.cache_dir == Path("data/cache") / name


def test_base_yaml_matches_dataclass_defaults() -> None:
    """base.yaml documents every default: it must agree with the dataclasses."""
    assert load_settings(CONFIG_DIR / "base.yaml").to_dict() == Settings().to_dict()


def test_preset_values_from_handover_table() -> None:
    laptop = load_settings(CONFIG_DIR / "laptop_tiny.yaml")
    assert laptop.data.train_sample == 30_000
    assert laptop.candidates.title_model is None
    assert laptop.ranking.use_catboost is False
    assert laptop.candidates.cooc_a == 0.5  # inherited from base
    mac = load_settings(CONFIG_DIR / "mac_m4pro.yaml")
    assert (mac.validation.n_val, mac.candidates.n_cand, mac.sequence.device) == (10_000, 100, "mps")
    colab = load_settings(CONFIG_DIR / "colab_gpu.yaml")
    assert (colab.data.train_sample, colab.candidates.ease_top, colab.sequence.device) == (
        500_000,
        30_000,
        "cuda",
    )


def test_overrides_are_parsed_as_yaml() -> None:
    s = load_settings(
        CONFIG_DIR / "mac_m4pro.yaml",
        [
            "candidates.n_cand=80",
            "candidates.title_model=null",
            "data.use_audio=false",
            "candidates.cooc_a=1",
        ],
    )
    assert s.candidates.n_cand == 80
    assert s.candidates.title_model is None
    assert s.data.use_audio is False
    assert s.candidates.cooc_a == 1.0 and isinstance(s.candidates.cooc_a, float)


@pytest.mark.parametrize(
    "override",
    ["candidates.n_cnad=5", "nosection.x=1", "candidates.n_cand=abc", "data.use_audio=1", "missing-equals"],
)
def test_bad_overrides_fail_loudly(override: str) -> None:
    with pytest.raises(ConfigError):
        load_settings(CONFIG_DIR / "base.yaml", [override])


def test_missing_file() -> None:
    with pytest.raises(ConfigError):
        load_settings("configs/does_not_exist.yaml")


def test_settings_are_immutable() -> None:
    s = load_settings(CONFIG_DIR / "base.yaml")
    with pytest.raises(AttributeError):
        s.candidates.n_cand = 1  # type: ignore[misc]
