"""Check the hypotheses of the mean solver's rounding bound independently."""

import sys
from collections import Counter
from fractions import Fraction
from itertools import product

import numpy as np

from yahtzee.roundoff import mean_error_bound
from yahtzee.rules import OFFICIAL
from yahtzee.solver import Tables
from yahtzee.study import DENOMINATOR, NUMERATOR


def test_transition_entries_are_single_rounded_exact_probabilities():
    t = Tables(OFFICIAL)
    assert t.P.dtype == np.float64
    assert len(t.rolls) == 252 and OFFICIAL.rolls == 3 and len(OFFICIAL.categories) == 13
    assert sys.float_info.radix == 2 and sys.float_info.mant_dig == 53
    for i, keep in enumerate(t.keeps):
        outcomes = Counter(
            tuple(sorted((*keep, *rest))) for rest in product(range(1, 7), repeat=5 - len(keep))
        )
        denominator = 6 ** (5 - len(keep))
        assert sum(outcomes.values()) == denominator
        exact = [Fraction(outcomes[roll], denominator) for roll in t.rolls]
        assert np.array_equal(t.P[i], [float(p) for p in exact])
        assert sum(exact) == 1


def test_roundoff_cannot_bridge_the_published_gap():
    bound = mean_error_bound()
    assert bound < Fraction(1, 10**8)
    quoted_value = Fraction("254.5896094820")
    quoted_fraction = Fraction(NUMERATOR, DENOMINATOR)
    # Include the half-unit rounding of the ten-place decimal quoted in the README.
    assert quoted_value - Fraction(1, 2 * 10**10) - bound > quoted_fraction
