import math

import pytest

from deezer_apc.domain.text import has_title, normalise_title


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("Chill  Vibes!!", "chill vibes"),
        ("  RAP-FR  ", "rap fr"),
        ("Été 2023", "ete 2023"),
        ("rap français", "rap francais"),
        ("Музыка", "музыка"),  # Cyrillic kept (the prototype erased it)
        ("日本の歌", "日本の歌"),
        ("🔥🔥", "🔥🔥"),  # emoji-only titles stay matchable
        ("Workout 💪", "workout 💪"),
        ("ＦＵＬＬＷＩＤＴＨ", "fullwidth"),  # NFKC
        ("Straße", "strasse"),  # casefold
        ("", ""),
        ("   ", ""),
        (None, ""),
        (math.nan, ""),
    ],
)
def test_normalise_title(raw: object, expected: str) -> None:
    assert normalise_title(raw) == expected


def test_non_latin_combining_marks_are_kept() -> None:
    hindi = "संगीत"  # Devanagari vowel signs are combining marks; dropping them would corrupt the word
    assert normalise_title(hindi) == hindi


@pytest.mark.parametrize(
    ("raw", "expected"), [("x", True), ("🔥", True), ("", False), (" ", False), (None, False)]
)
def test_has_title(raw: object, expected: bool) -> None:
    assert has_title(raw) is expected
