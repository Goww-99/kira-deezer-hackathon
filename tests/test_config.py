from pathlib import Path

import pytest

from deezer_apc.config import ConfigError, Settings, anchor_paths, load_settings, with_overrides
from tests.conftest import CONFIG_DIR, REPO_ROOT

PRESETS = ["base", "mac_m4pro", "laptop_tiny", "colab_gpu", "mac_air"]


@pytest.mark.parametrize("name", PRESETS)
def test_every_preset_loads(name: str) -> None:
    settings = load_settings(CONFIG_DIR / f"{name}.yaml")
    assert isinstance(settings, Settings)
    assert settings.profile == name
    assert settings.cache_dir == REPO_ROOT / "data" / "cache" / name  # anchored at the project root


def test_base_yaml_matches_dataclass_defaults() -> None:
    """base.yaml documents every default: it must agree with the dataclasses."""
    assert load_settings(CONFIG_DIR / "base.yaml").to_dict() == anchor_paths(Settings(), REPO_ROOT).to_dict()


def test_preset_values_from_handover_table() -> None:
    laptop = load_settings(CONFIG_DIR / "laptop_tiny.yaml")
    assert laptop.data.train_sample == 30_000
    assert laptop.candidates.title_model is None
    assert laptop.ranking.use_catboost is False
    assert laptop.candidates.cooc_a == 0.5  # inherited from base
    mac = load_settings(CONFIG_DIR / "mac_m4pro.yaml")
    assert (mac.validation.n_val, mac.candidates.n_cand, mac.sequence.device) == (10_000, 200, "mps")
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


def test_paths_do_not_depend_on_working_directory(tmp_path, monkeypatch) -> None:
    monkeypatch.chdir(tmp_path)
    s = load_settings(CONFIG_DIR / "mac_m4pro.yaml")
    assert (
        Path(s.data.raw_dir) == REPO_ROOT / "data" / "raw"
    )  # symlinks (data/raw -> ../Dataset) not resolved
    assert Path(s.output.experiments_csv) == REPO_ROOT / "outputs" / "experiments.csv"
    absolute = load_settings(CONFIG_DIR / "mac_m4pro.yaml", [f"data.raw_dir={tmp_path.as_posix()}"])
    assert Path(absolute.data.raw_dir) == tmp_path


def test_with_overrides_copies() -> None:
    s = load_settings(CONFIG_DIR / "base.yaml")
    t = with_overrides(s, ["candidates.cooc_c=0.0", "level2.tune_weights=false"])
    assert t.candidates.cooc_c == 0.0 and not t.level2.tune_weights
    assert s.candidates.cooc_c == 0.3  # original untouched
