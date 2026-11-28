import numpy as np
import pandas as pd
import pytest

from deezer_apc.domain.scenarios import Scenario
from deezer_apc.submission.writer import SubmissionError, check_submission, fill_predictions, write_submission
from tests.factories import make_playlists

SONGS = np.array([f"{100 + i}" for i in range(80)], dtype=object)


@pytest.fixture()
def test_input():
    return make_playlists(
        [[0, 1], [], [2, 3, 4]],
        titles=["x", "y", None],
        scenarios=[Scenario.OTHER, Scenario.TITLE_ONLY, Scenario.OTHER],
        ids=["111", "222", "333"],
    )


def _preds(test_input) -> np.ndarray:
    fallback = np.arange(80)
    top = np.full((3, 50), -1)
    top[0, :3] = [1, 9, 9]  # seed + duplicate are removed
    return fill_predictions(top, test_input, fallback)


def test_fill_predictions(test_input) -> None:
    preds = _preds(test_input)
    assert preds.shape == (3, 50)
    assert preds[0, 0] == 9  # model prediction kept first
    for i in range(3):
        assert len(set(preds[i])) == 50
        assert not set(preds[i]) & set(test_input.tracks(i).tolist())


def test_write_and_check(tmp_path, test_input) -> None:
    check = write_submission(tmp_path / "s.csv", test_input, _preds(test_input), SONGS, include_controls=True)
    assert check.rows == 150 and check.evaluated_playlists == 1 and check.control_playlists == 2
    default = write_submission(tmp_path / "d.csv", test_input, _preds(test_input), SONGS)
    assert default.rows == 50 and default.control_playlists == 0  # controls left out by default
    text = (tmp_path / "s.csv").read_text(encoding="utf-8")
    assert text.startswith("playlist_id,rank,track_id\n111,1,109\n")


def _written(tmp_path, test_input) -> pd.DataFrame:
    write_submission(tmp_path / "s.csv", test_input, _preds(test_input), SONGS, include_controls=True)
    return pd.read_csv(tmp_path / "s.csv", dtype=str)


def _expect_error(tmp_path, test_input, frame: pd.DataFrame, message: str) -> None:
    frame.to_csv(tmp_path / "bad.csv", index=False)
    with pytest.raises(SubmissionError, match=message):
        check_submission(tmp_path / "bad.csv", test_input, SONGS)


def test_controls_are_optional(tmp_path, test_input) -> None:
    sub = _written(tmp_path, test_input)
    sub[sub.playlist_id == "222"].to_csv(tmp_path / "only_eval.csv", index=False)
    assert check_submission(tmp_path / "only_eval.csv", test_input, SONGS).evaluated_playlists == 1


@pytest.mark.parametrize(
    ("mutate", "message"),
    [
        (lambda s: s.rename(columns={"track_id": "song_id"}), "header"),
        (lambda s: s.iloc[1:], "exactly 50 rows"),
        (lambda s: s.assign(track_id=s.track_id.where(s.index != 1, s.track_id[0])), "duplicate"),
        (lambda s: s.assign(track_id=s.track_id.where(s.index != 0, "100")), "provided track"),
        (lambda s: s.assign(track_id=s.track_id.where(s.index != 0, "999999")), "not in the metadata"),
        (lambda s: s[s.playlist_id != "222"], "evaluated test playlists missing"),
        (
            lambda s: s.assign(playlist_id=s.playlist_id.where(s.playlist_id != "111", "444")),
            "not in the test",
        ),
        (lambda s: s.assign(rank=s["rank"].where(s.index != 0, "7")), "ranks"),
    ],
)
def test_each_rule_is_enforced(tmp_path, test_input, mutate, message) -> None:
    _expect_error(tmp_path, test_input, mutate(_written(tmp_path, test_input)), message)


def test_ids_stay_strings(tmp_path) -> None:
    test_input = make_playlists([[]], titles=["t"], scenarios=[Scenario.TITLE_ONLY], ids=["007"])
    preds = fill_predictions(np.full((1, 50), -1), test_input, np.arange(80))
    write_submission(tmp_path / "s.csv", test_input, preds, SONGS)
    assert (tmp_path / "s.csv").read_text(encoding="utf-8").splitlines()[1].startswith("007,1,")
