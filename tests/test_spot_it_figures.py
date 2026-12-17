"""The committed SVG figures of the README are what `spot_it/figures.py` draws, byte for byte."""

from itertools import combinations

import pytest

from spot_it import chance, figures
from spot_it.plane import projective_plane


@pytest.mark.parametrize("name", sorted(figures.FIGURES))
def test_committed_figure_is_current(name):
    committed = (figures.OUT / f"{name}.svg").read_bytes()
    assert figures.FIGURES[name]().encode("utf-8") == committed


def test_drawn_points_have_exactly_the_drawn_shared_symbols():
    deck = projective_plane(3)
    cards = {name: deck[i] for name, i in figures.TRIPLET_CARDS.items()}
    assert len(deck) == 13 and all(len(c) == 4 for c in deck)
    assert cards == {
        "A": {1, 4, 7, 10},
        "B": {0, 1, 2, 3},
        "C": {3, 6, 8, 10},
        "D": {2, 6, 7, 11},
        "E": {1, 6, 9, 12},
    }
    triplets = {
        names: set.intersection(*(set(cards[n]) for n in names)) for names in combinations(cards, 3)
    }
    assert {names: shared for names, shared in triplets.items() if shared} == {
        ("A", "B", "E"): {1},
        ("C", "D", "E"): {6},
    }
    # Directly test every possible fifth card, including the eight not drawn.
    four = [cards[n] for n in "ABCD"]
    for extra in deck:
        if extra not in four:
            assert any(a & b & extra for a, b in combinations(four, 2))


def test_small_decks_triplet_free_fours_are_exactly_its_conics():
    deck = projective_plane(3)
    brute = {
        frozenset(hand)
        for hand in combinations(range(len(deck)), 4)
        if not any(deck[a] & deck[b] & deck[c] for a, b, c in combinations(hand, 3))
    }
    assert brute == chance.conics(3)
    for hand in combinations(range(len(deck)), 5):
        assert any(deck[a] & deck[b] & deck[c] for a, b, c in combinations(hand, 3))
