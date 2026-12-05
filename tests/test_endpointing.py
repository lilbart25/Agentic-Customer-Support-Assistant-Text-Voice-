"""Lexical end-of-turn rule."""

import pytest

from src.voice.endpointing import connector, ends_mid_thought


@pytest.mark.parametrize("text, why", [
    ("Mera order DH-1004, matlab", "connector:matlab"),
    ("Mera order DH-1004 maklab.", "connector:matlab"),     # Whisper's spelling on my h02 clip
    ("I want to return DH-1001 and", "connector:and"),
    ("Mera order aya nahi kyonki", "connector:kyunki"),
    ("so I was thinking, umm", "filler:umm"),
    ("where is my order,", "trailing:,"),
    ("where is my order...", "trailing:..."),
    ("where is my order…", "trailing:…"),
])
def test_unfinished(text, why):
    assert ends_mid_thought(text) == why


@pytest.mark.parametrize("text", [
    "Where is my order DH-1004?",
    "Wait, wrong order.",
    "Mera order DH-1004 kab aayega?",
    "I'd like to return it, and get my money back.",  # connector inside, not at the end
    "Is it waterproof or not",                       # 'not', not 'or'
    "",
])
def test_finished(text):
    assert ends_mid_thought(text) is None


def test_short_connectors_match_only_exactly():
    assert connector("so") == "so" and connector("to") is None and connector("sp") is None
    assert connector("matlab") == "matlab" and connector("mattlab") == "matlab" and connector("market") is None
