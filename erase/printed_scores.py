"""Exact mean leftover counts for printed pairs-only Erase, 44-card deck.

Synthetic random policy: choose uniformly among legal physical card pairs,
including repeated-valued center cards as distinct available pair choices.
This is not a fitted model of human play.
"""

from fractions import Fraction
from functools import cache
from itertools import product
from math import comb


def choose(n, k):
    return comb(n, k) if 0 <= k <= n else 0


@cache
def random_left(x, y, a, b):
    branches = []
    if x * y:
        branches.append((x * y, random_left(x - 1, y - 1, a, b)))
    if x * b:
        branches.append((x * b, random_left(x - 1, y, a, b)))
    if y * a:
        branches.append((y * a, random_left(x, y - 1, a, b)))
    if not branches:
        return Fraction(x + y)
    return sum((w * v for w, v in branches), Fraction()) / sum(w for w, _ in branches)


def optimal(x, y, a, b):
    if a and b:
        return 0
    if b:
        return max(y - x, 0)
    if a:
        return max(x - y, 0)
    return abs(x - y)


@cache
def exhaustive_best(x, y, a, b):
    following = []
    if x * y:
        following.append(exhaustive_best(x - 1, y - 1, a, b))
    if x * b:
        following.append(exhaustive_best(x - 1, y, a, b))
    if y * a:
        following.append(exhaustive_best(x, y - 1, a, b))
    return min(following) if following else x + y


def means():
    """Exact mean cards left per hand, as fractions, for each way of playing."""
    denominator = comb(44, 7) * comb(37, 4)
    totals = [Fraction(), Fraction(), Fraction()]
    mass = 0
    for x, y, a, b in product(range(5), repeat=4):
        assert exhaustive_best(x, y, a, b) == optimal(x, y, a, b)
        weight = (
            choose(4, x)
            * choose(4, y)
            * choose(36, 7 - x - y)
            * choose(4 - x, a)
            * choose(4 - y, b)
            * choose(29 + x + y, 4 - a - b)
        )
        if not weight:
            continue
        mass += weight
        center_first = abs((0 if b else x) - (0 if a else y))
        for index, value in enumerate((optimal(x, y, a, b), random_left(x, y, a, b), center_first)):
            totals[index] += weight * value
    assert mass == denominator
    # Five complementary classes have identical marginal laws. The class of
    # fives has policy-independent leftovers. Linearity needs no independence.
    fives = sum(
        choose(4, x)
        * choose(40, 7 - x)
        * choose(4 - x, a)
        * choose(33 + x, 4 - a)
        * (0 if a else x % 2)
        for x, a in product(range(5), repeat=2)
    )
    names = ("optimal", "random physical pair", "center first")
    return {
        name: (5 * value + fives) / denominator for name, value in zip(names, totals, strict=True)
    }


def main():
    for name, expectation in means().items():
        print(name, float(expectation), expectation)


if __name__ == "__main__":
    main()
