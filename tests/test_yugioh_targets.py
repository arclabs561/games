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
