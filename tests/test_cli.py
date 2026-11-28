import subprocess
import sys

import yaml

from deezer_apc.cli import main
from tests.conftest import CONFIG_DIR, REPO_ROOT


def test_show_config_applies_overrides(capsys) -> None:
    code = main(["show-config", "--config", str(CONFIG_DIR / "laptop_tiny.yaml")])
    assert code == 0
    printed = yaml.safe_load(capsys.readouterr().out)
    assert printed["profile"] == "laptop_tiny"
    assert printed["candidates"]["n_cand"] == 50


def test_bad_override_returns_error_code() -> None:
    assert (
        main(["validate-data", "--config", str(CONFIG_DIR / "base.yaml"), "--set", "candidates.nope=1"]) == 2
    )


def test_unimplemented_command_says_so() -> None:
    assert main(["run", "--level", "3", "--config", str(CONFIG_DIR / "base.yaml")]) == 3


def test_module_entry_point() -> None:
    result = subprocess.run(
        [sys.executable, "-m", "deezer_apc", "--help"], capture_output=True, text=True, cwd=REPO_ROOT
    )
    assert result.returncode == 0
    assert "validate-data" in result.stdout
