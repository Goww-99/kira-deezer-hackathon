import numpy as np
import pandas as pd
import pytest

from deezer_apc.data.catalog import MISSING_CODE, build_catalog, popularity_score


def test_popularity_direction_follows_official_definition() -> None:
    """1 = least popular, 1,000,000 = most popular, 0 = unranked (treated as least popular)."""
    score = popularity_score(np.array([0, 1, 500_000, 1_000_000]))
    assert score[0] == 0.0
    assert score[3] == pytest.approx(1.0)
    assert score[1] < score[2] < score[3]
    assert score.dtype == np.float32


def test_popularity_out_of_range_is_rejected() -> None:
    with pytest.raises(ValueError):
        popularity_score(np.array([1_000_001]))


def _frame() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "song_id": ["100", "200", "300"],
            "artist_id": ["a9", None, "a9"],
            "album_id": ["x", "y", "z"],
            "artist_name": ["Same Name", "Same Name", "Other"],
            "popularity_rank": [0, 1_000_000, None],
        }
    )


def test_build_catalog_uses_ids_not_names() -> None:
    cat = build_catalog(_frame())
    assert cat.artist[0] == cat.artist[2]  # same artist_id, different names
    assert cat.artist[1] == MISSING_CODE  # same name as row 0, but no artist_id
    assert len(set(cat.album.tolist())) == 3


def test_unranked_flag_and_missing_rank() -> None:
    cat = build_catalog(_frame())
    assert cat.is_unranked.tolist() == [True, False, True]  # null rank treated as unranked
    assert cat.popularity_score[1] == pytest.approx(1.0)
    assert cat.song_ids.dtype == object and cat.song_ids[0] == "100"


def test_unsorted_metadata_is_rejected() -> None:
    with pytest.raises(ValueError):
        build_catalog(_frame().iloc[::-1])


def test_frame_roundtrip() -> None:
    cat = build_catalog(_frame())
    back = type(cat).from_frame(cat.to_frame())
    for name in ("song_ids", "artist", "album", "popularity_rank"):
        np.testing.assert_array_equal(getattr(back, name), getattr(cat, name))
