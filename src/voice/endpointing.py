"""Lexical end-of-turn rule: does the transcript end mid-thought?

The VAD ends an utterance after 600 ms of silence. Some callers pause longer than that in
the middle of a sentence, typically right after a connector: "mera order DH-1004...
matlab" [1.1 s pause] "kab aayega". The transcript is needed anyway, so it is checked
before answering:

- ends with a comma, an ellipsis or a dash, or
- its last word is a connector or a filler from the per-language lists below
  -> hold: keep listening for up to HOLD_S more; if the caller goes on, the two parts are
     transcribed together as one turn. Otherwise answer what we have.

Whisper is forced to English (stt.py), so Hindi words come back in rough spellings
("maklab" for "matlab"). Connectors of 5+ letters also match at edit distance 1; shorter
ones only exactly, since a one-letter change of "so" or "or" is another common word.
"""

from __future__ import annotations

import re

HOLD_S = 1.5

CONNECTORS = {
    "en": {"and", "but", "so", "because", "or"},
    "hi": {"aur", "matlab", "toh", "lekin", "kyunki"},
}
FILLERS = {"um", "umm", "uh", "uhh", "er", "hmm"}
TRAILING_MARKS = (",", "...", "…", "-", "—", "–")

_WORD = re.compile(r"[a-z]+")
_WORDS = {word: lang for lang, words in CONNECTORS.items() for word in words}


def _within_one_edit(a: str, b: str) -> bool:
    if abs(len(a) - len(b)) > 1:
        return False
    if len(a) == len(b):
        return sum(x != y for x, y in zip(a, b)) <= 1
    short, long_ = sorted((a, b), key=len)
    return any(long_[:i] + long_[i + 1:] == short for i in range(len(long_)))


def connector(word: str) -> str | None:
    """The connector `word` stands for, or None."""
    if word in _WORDS:
        return word
    if len(word) >= 5:
        for known in _WORDS:
            if len(known) >= 5 and _within_one_edit(word, known):
                return known
    return None


def ends_mid_thought(text: str) -> str | None:
    """Why the transcript looks unfinished ("connector:matlab", "trailing:,", "filler:umm"), or None."""
    stripped = text.strip()
    for mark in TRAILING_MARKS:
        if stripped.endswith(mark):
            return f"trailing:{mark}"
    words = _WORD.findall(stripped.lower())
    if not words:
        return None
    last = words[-1]
    if last in FILLERS:
        return f"filler:{last}"
    found = connector(last)
    return f"connector:{found}" if found else None
