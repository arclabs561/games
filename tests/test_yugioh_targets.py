"""Check search-target survival by listing every banished subset."""

from fractions import Fraction
from itertools import combinations
from math import comb

from yugioh.targets import p_available


def test_target_survival_exhaustively():
    for remaining in range(9):
        for targets in range(remaining + 1):
            for banished in range(remaining + 1):
                good = sum(
                    not set(range(targets)).issubset(removed)
                    for removed in combinations(range(remaining), banished)
                )
                assert p_available(remaining, targets, banished) == Fraction(
                    good, comb(remaining, banished)
                )


def test_known_hand_changes_search_success():
    assert p_available(35, 1, 10) == Fraction(5, 7)
    assert p_available(35, 2, 10) == Fraction(110, 119)
    assert p_available(35, 0, 10) == 0


def test_rabbit_can_lose_a_target_to_the_hand_or_the_banish():
    from yugioh.rabbit import plays

    assert plays((1, 0, 1, 2), 2)
    assert not plays((1, 0, 2, 4), 1)
    assert not plays((1, 0, 1, 5), 1)
    assert not plays((0, 1, 0, 5), 0)
    assert len(plays((1, 2, 1, 2), 2)) == 4


def test_rabbit_against_physical_cards():
    from collections import Counter
    from itertools import permutations

    from yugioh.rabbit import count

    cards = "RGGWWW..."
    deck = set(range(len(cards)))
    tally = Counter()

    def can_play(hand, left):
        for first in hand:
            if cards[first] == "G" and any(cards[i] != "." for i in hand - {first}):
                return True
            if cards[first] == "R" and any(
                cards[a] == cards[b] == "W" for a, b in combinations(left, 2)
            ):
                return True
        return False

    for h in combinations(deck, 2):
        opening = set(h)
        before = can_play(opening, deck - opening)
        for b in combinations(deck - opening, 2):
            left = deck - opening - set(b)
            for extra in left:
                final = opening | {extra}
                after = can_play(final, left - {extra})
                role = any(
                    cards[i] in "RG" and cards[j] in "RGW" for i, j in permutations(final, 2)
                )
                tally["all"] += 1
                tally["before"] += before
                tally["after"] += after
                tally["choose"] += before or after
                tally["rescued"] += after and not before
                tally["spoiled"] += before and not after
                tally["role"] += role
                tally["false positive"] += role and not after
                tally["false negative"] += after and not role
    assert tally["all"] == 3780
    assert tally == count((1, 2, 3, 3), held=2, banish=2, draw=1)


def test_rabbit_table_and_policy():
    from pathlib import Path

    from yugioh import rabbit

    c = rabbit.count()
    assert c["choose"] == c["before"] + c["rescued"] == c["after"] + c["spoiled"]
    assert c["role"] - c["false positive"] + c["false negative"] == c["after"]
    assert Fraction(c["choose"], c["all"]) == Fraction(21431, 88179)
    assert (Path(rabbit.__file__).parent / "results" / "rabbit.md").read_text() == rabbit.report()
