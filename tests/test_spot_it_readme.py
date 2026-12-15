"""The Spot It opening describes the constructed deck, not a frozen set of digits."""

from math import comb
from pathlib import Path

import pytest

from spot_it.plane import projective_plane

README = Path(__file__).resolve().parents[1] / "spot_it" / "README.md"


def check_deck_claims(text: str):
    deck = projective_plane(7)
    box = deck[2:]
    size = len(deck[0])
    assert f"on the {len(box)} cards." in text
    assert f"has {len(box)} round cards with {size} symbols on each" in text
    assert f"checks all {comb(len(deck), 2):,} ways to remove two cards" in text


def test_deck_claims_match_construction():
    check_deck_claims(README.read_text())


def test_wrong_box_size_is_rejected_even_when_number_occurs_elsewhere():
    text = README.read_text().replace("on the 55 cards.", "on the 57 cards.")
    with pytest.raises(AssertionError):
        check_deck_claims(text)


def test_unrelated_citation_number_does_not_change_deck_claims():
    check_deck_claims(README.read_text() + "\nReference: https://example.org/2027/123456\n")
