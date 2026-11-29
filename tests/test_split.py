import numpy as np
import pytest

from deezer_apc.config import ValidationSettings, load_settings
from deezer_apc.data.loader import read_raw_dataset
from deezer_apc.domain.scenarios import SPEC_BY_SCENARIO, TEST_MIX, Scenario
from deezer_apc.validation.split import allocate, build_split, split_table
from tests.conftest import CONFIG_DIR
from tests.factories import make_playlists


@pytest.fixture(scope="module")
def train(synthetic_data, tmp_path_factory):
    import shutil

    folder = tmp_path_factory.mktemp("split_cfg")
    shutil.copy(CONFIG_DIR / "base.yaml", folder / "base.yaml")
    (folder / "s.yaml").write_text(
        f"data:\n  raw_dir: {synthetic_data.raw_dir.as_posix()}\n  cache_dir: {(folder / 'c').as_posix()}\n",
        encoding="utf-8",
    )
    return read_raw_dataset(load_settings(folder / "s.yaml")).train


def test_allocation_follows_test_mix() -> None:
    counts = allocate(20_000)
    assert sum(counts.values()) == 20_000
    assert counts[SPEC_BY_SCENARIO[Scenario.TITLE_10]] == 10_000
    assert counts[SPEC_BY_SCENARIO[Scenario.TITLE_ONLY]] == round(20_000 * 702 / 7000)
    assert sum(allocate(7).values()) == 7


def test_reproducible_from_seed(train) -> None:
    a = build_split(train, ValidationSettings(n_val=200, seed=3))
    b = build_split(train, ValidationSettings(n_val=200, seed=3))
    c = build_split(train, ValidationSettings(n_val=200, seed=4))
    np.testing.assert_array_equal(a.queries.ids, b.queries.ids)
    np.testing.assert_array_equal(a.hidden_items, b.hidden_items)
    assert set(a.queries.ids) != set(c.queries.ids)


def test_cuts_follow_scenarios(train) -> None:
    split = build_split(train, ValidationSettings(n_val=200, seed=0))
    row_of = {pid: i for i, pid in enumerate(train.ids)}
    assert len(set(split.queries.ids)) == len(split)  # each playlist once
    for i in range(len(split)):
        spec = SPEC_BY_SCENARIO[split.queries.scenarios[i]]
        full = train.tracks(row_of[split.queries.ids[i]])
        seeds, hidden = split.queries.tracks(i), split.hidden(i)
        assert len(seeds) == spec.n_seeds and len(hidden) >= 1
        assert sorted(np.concatenate([seeds, hidden])) == sorted(full)
        if spec.random_seeds:
            pos = np.flatnonzero(np.isin(full, seeds))
            np.testing.assert_array_equal(full[pos], seeds)  # random positions, playlist order kept
        else:
            np.testing.assert_array_equal(seeds, full[: spec.n_seeds])  # first k
            np.testing.assert_array_equal(hidden, full[spec.n_seeds :])
        assert split.queries.has_title[i] == spec.has_title
        if spec.has_title:
            assert split.queries.titles[i] == train.titles[row_of[split.queries.ids[i]]] != ""
        else:
            assert split.queries.titles[i] == "" and split.queries.titles_raw[i] is None


def test_parts_alternate_inside_each_scenario(train) -> None:
    split = build_split(train, ValidationSettings(n_val=200, seed=0))
    table = split_table(split)
    for spec in TEST_MIX:
        row = table[str(spec.scenario)]
        assert abs(row["A"] - row["B"]) <= 1
    assert sum(r["A"] + r["B"] for r in table.values()) == 200


def test_too_few_long_playlists_gives_fewer_rows(caplog) -> None:
    short = make_playlists([list(range(i, i + 8)) for i in range(40)], titles=["t"] * 40)  # 8 tracks each
    split = build_split(short, ValidationSettings(n_val=40, seed=0))
    assert "title_10: only 0 eligible" in caplog.text  # needs > 10 tracks
    assert "title_25rand: only 0 eligible" in caplog.text
    assert 0 < len(split) < 40
    assert {str(s) for s in split.queries.scenarios} == {"title_only", "title_1", "first5"}
