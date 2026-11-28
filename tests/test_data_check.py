import json

from deezer_apc.cli import main
from deezer_apc.config import load_settings
from deezer_apc.pipelines.data_check import SUMMARY_FILE, validate_data


def test_summary_contents(synthetic_config) -> None:
    settings = load_settings(synthetic_config)
    summary, text = validate_data(settings)
    assert summary["train"]["playlists_loaded"] == 800
    assert summary["test"]["scenarios"]["title_10"]["found"] == 6
    assert summary["test"]["scenarios"]["other"]["found"] == 3
    assert 0.99 < summary["test"]["track_occurrences_in_metadata"] < 1.0
    assert summary["catalog"]["collab_dim"] == 16
    assert summary["files"]["train"] == 2
    for needle in ("Train playlists", "Catalogue", "title_25rand", "title coverage"):
        assert needle in text
    saved = json.loads((settings.cache_dir / SUMMARY_FILE).read_text(encoding="utf-8"))
    assert saved["test"]["playlists"] == 39


def test_cli_validate_data(synthetic_config, capsys) -> None:
    assert main(["validate-data", "--config", str(synthetic_config)]) == 0
    assert "scenario" in capsys.readouterr().out


def test_cli_reports_schema_error(synthetic_config, tmp_path) -> None:
    code = main(
        ["validate-data", "--config", str(synthetic_config), "--set", f"data.raw_dir={tmp_path}/none"]
    )
    assert code == 1
