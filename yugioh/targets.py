"""A searcher's target must still be in the deck, conditional on the known hand.

This is a target-availability calculation, not a legal-combo simulator. Targets in
the hand are excluded: whether they substitute for searching depends on the card.
"""

from fractions import Fraction
from math import comb


def p_available(remaining: int, targets: int, banished: int) -> Fraction:
    """Chance at least one target survives a uniform banish from the remaining deck."""
    if not 0 <= targets <= remaining or not 0 <= banished <= remaining:
        raise ValueError("targets and banished cards must fit in the remaining deck")
    if banished < targets:
        return Fraction(1)
    lost = comb(remaining - targets, banished - targets)
    return 1 - Fraction(lost, comb(remaining, banished))
