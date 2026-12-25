"""When the order of play matters under the printed rules, and what a forgotten pair costs.

Each pair of values that makes ten is separate from the others, so every total here is a sum
or a product over the pairs 0-10, 1-9, 2-8, 3-7 and 4-6, and the fives.
"""

from collections import Counter
from fractions import Fraction
from itertools import product
from math import comb

from printed_match import policy_change
from printed_scores import means, optimal

HAND, CENTER, COPIES = 7, 4, 4
DEALS = comb(44, HAND) * comb(37, CENTER)


def at_stake(x, y, a, b):
    """Cards the worst order leaves beyond the best, holding x and y with a and b in the center."""
    return min(x, y) if bool(a) != bool(b) else 0


def splits():
    """Ways to put the four copies of one value in the hand and in the center."""
    for x, a in product(range(COPIES + 1), repeat=2):
        if x + a <= COPIES:
            yield x, a, comb(COPIES, x) * comb(COPIES - x, a)


def choices():
    """Deals by (pairs of values where order matters, cards at stake in all of them)."""
    pair = Counter()
    for (x, a, w), (y, b, z) in product(splits(), repeat=2):
        stake = at_stake(x, y, a, b)
        pair[x + y, a + b, bool(stake), stake] += w * z
    states = Counter({(x, a, 0, 0): w for x, a, w in splits()})  # the fives
    for _ in range(5):
        following = Counter()
        for (h, c, n, s), w in states.items():
            for (i, j, m, t), z in pair.items():
                if h + i <= HAND and c + j <= CENTER:
                    following[h + i, c + j, n + m, s + t] += w * z
        states = following
    deals = {(n, s): w for (h, c, n, s), w in states.items() if (h, c) == (HAND, CENTER)}
    assert sum(deals.values()) == DEALS
    return deals


def forgotten():
    """Mean extra cards left by a player who takes hand pairs first but forgets one fact."""

    def mean(left):
        return (
            sum(
                Fraction(
                    w
                    * z
                    * left(x, y, a, b)
                    * comb(36, HAND - x - y)
                    * comb(29 + x + y, CENTER - a - b)
                )
                for (x, a, w), (y, b, z) in product(splits(), repeat=2)
                if x + y <= HAND and a + b <= CENTER
            )
            / DEALS
        )

    fives = sum(
        Fraction(w * (x - (0 if a else x % 2)) * comb(40, HAND - x) * comb(33 + x, CENTER - a))
        for x, a, w in splits()
    )
    return {
        "pair": mean(lambda x, y, a, b: x + y - optimal(x, y, a, b)),
        "fives": fives / DEALS,
    }


def left_showing():
    """Chance that a ten a player never spots can still be seen when the hand is over."""
    pair = sum(
        w * z * comb(36, HAND - x - y) * comb(29 + x + y, CENTER - a - b)
        for (x, a, w), (y, b, z) in product(splits(), repeat=2)
        if x + y <= HAND and a + b <= CENTER and ((x and (y or b)) or (y and a))
    )
    fives = sum(
        w * comb(40, HAND - x) * comb(33 + x, CENTER - a)
        for x, a, w in splits()
        if x > 1 or (x and a)
    )
    return pair / DEALS, fives / DEALS


def report():
    deals = choices()
    assert sum(s * w for (_, s), w in deals.items()) == DEALS * (
        means()["center first"] - means()["optimal"]
    )
    some = sum(w for (n, _), w in deals.items() if n)
    by_stake = Counter()
    for (_, s), w in deals.items():
        by_stake[s] += w
    order = means()
    lost = forgotten()
    pair_shows, fives_show = left_showing()
    return {
        "deals": DEALS,
        "matters": some,
        "matters_rate": some / DEALS,
        "by_stake": {str(s): w for s, w in sorted(by_stake.items())},
        "mean_stake_if_matters": float(sum(s * w for s, w in by_stake.items()) / Fraction(some)),
        "worst_order_costs": float(order["center first"] - order["optimal"]),
        "random_order_costs": float(order["random physical pair"] - order["optimal"]),
        "forgotten_pair_left": float(order["optimal"] + lost["pair"]),
        "forgotten_pair_costs": float(lost["pair"]),
        "forgotten_fives_costs": float(lost["fives"]),
        "forgotten_pair_shows": pair_shows,
        "forgotten_pair_shows_in_five": 1 - (1 - pair_shows) ** 5,
        "forgotten_fives_shows": fives_show,
        "forgotten_pair_match": policy_change(policy="hand", forgets="pair"),
        "forgotten_fives_match": policy_change(policy="hand", forgets="fives"),
    }


if __name__ == "__main__":
    import json

    print(json.dumps(report(), indent=2))
