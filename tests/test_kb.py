"""The KB must only contain numbers that come from the policy table."""

import re
from pathlib import Path

import pytest

KB_DIR = Path(__file__).resolve().parent.parent / "kb"
DOCS = sorted(KB_DIR.glob("*.md"))

# Every number the policy table allows a KB doc to state.
ALLOWED_NUMBERS = {
    "7",      # return window, days from delivery
    "2–4",    # metro delivery estimate, days
    "4–7",    # rest of India delivery estimate, days
    "1",      # warranty, years
    "4,999",  # price (MRP), doc 1 only
}

LIST_MARKER = re.compile(r"^\s*\d+\.\s", re.MULTILINE)
NUMBER = re.compile(r"\d[\d,]*(?:–\d+)?")


def numbers_in(text: str) -> list[str]:
    return NUMBER.findall(LIST_MARKER.sub("", text))


def test_fourteen_docs():
    assert len(DOCS) == 14


@pytest.mark.parametrize("doc", DOCS, ids=lambda p: p.name)
def test_word_count_in_range(doc):
    words = len(doc.read_text(encoding="utf-8").split())
    assert 150 <= words <= 300, f"{doc.name}: {words} words"


@pytest.mark.parametrize("doc", DOCS, ids=lambda p: p.name)
def test_only_policy_numbers(doc):
    found = set(numbers_in(doc.read_text(encoding="utf-8")))
    assert found <= ALLOWED_NUMBERS, f"{doc.name}: {found - ALLOWED_NUMBERS}"


def test_price_only_in_product_overview():
    with_price = [d.name for d in DOCS if "4,999" in d.read_text(encoding="utf-8")]
    assert with_price == ["01_product_overview.md"]
