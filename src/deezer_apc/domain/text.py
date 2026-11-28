"""Title normalisation. Pure Python, no I/O.

Unlike the prototype (which kept only ``a-z0-9`` and erased Cyrillic, CJK, Arabic, emoji, ...), this keeps
every Unicode letter, digit and symbol such as emoji. Accents are stripped only from Latin letters,
because combining marks are essential in scripts such as Devanagari or Thai.
"""

from __future__ import annotations

import re
import unicodedata

_SPACES = re.compile(r"\s+")
_KEPT_CATEGORIES = {"So"}  # "Symbol, other": emoji and pictographs


def has_title(raw: object) -> bool:
    """True if a raw title value is a non-blank string (None / NaN / pd.NA / '' -> False)."""
    return isinstance(raw, str) and raw.strip() != ""


def normalise_title(raw: object) -> str:
    """Normalise a playlist title for exact matching.

    Steps: NFKC + casefold, strip accents from Latin letters, replace every character that is not a
    letter, digit or emoji by a space, collapse spaces.

    Examples:
        ``"Chill  Vibes!!"`` -> ``"chill vibes"``; ``"Été 2023"`` -> ``"ete 2023"``;
        ``"Музыка"`` -> ``"музыка"``; ``"🔥🔥"`` -> ``"🔥🔥"``; ``None`` -> ``""``.
    """
    if not has_title(raw):
        return ""
    text = unicodedata.normalize("NFKD", unicodedata.normalize("NFKC", str(raw)).casefold())
    kept: list[str] = []
    for ch in text:
        if unicodedata.category(ch).startswith("M"):  # combining / vowel marks (Mn, Mc, Me)
            if kept and kept[-1].isascii():
                continue  # accent on a Latin letter: drop
            kept.append(ch)
        elif ch.isalnum() or unicodedata.category(ch) in _KEPT_CATEGORIES:
            kept.append(ch)
        else:
            kept.append(" ")
    return _SPACES.sub(" ", unicodedata.normalize("NFC", "".join(kept))).strip()
