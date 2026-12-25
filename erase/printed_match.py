"""Printed Erase for two players. Fresh common deal each round.

Compute the exact joint distribution of the score gap by pooling over
complementary values. A random choice among legal physical pairs has the
same relative probabilities within each class, regardless of the other
classes. Interleaving classes cannot alter their cards or final scores.
"""

import json
from collections import Counter
from fractions import Fraction
from functools import cache
from itertools import product
from math import comb, gcd, lcm
from pathlib import Path

from printed_scores import optimal, random_left


@cache
def scores(x, y, a, b, policy):
    if policy == "hand":
        return {optimal(x, y, a, b): Fraction(1)}
    if policy == "center":
        return {abs((0 if b else x) - (0 if a else y)): Fraction(1)}
    choices = [(x * y, x - 1, y - 1), (x * b, x - 1, y), (y * a, x, y - 1)]
    total = sum(w for w, _, _ in choices)
    if not total:
        return {x + y: Fraction(1)}
    result = Counter()
    for w, i, j in choices:
        if w:
            for value, p in scores(i, j, a, b, policy).items():
                result[value] += Fraction(w, total) * p
    assert sum(result.values()) == 1
    assert sum(v * p for v, p in result.items()) == random_left(x, y, a, b)
    return result


def count_local(p1, p2):
    # Allocate the four physical copies of one value to A, B, center, rest.
    parts = {
        (x, y, z): comb(4, x) * comb(4 - x, y) * comb(4 - x - y, z)
        for x, y, z in product(range(5), repeat=3)
        if x + y + z <= 4
    }
    assert sum(parts.values()) == 4**4
    pair = Counter()
    fives = Counter()
    for (x, u, a), w in parts.items():
        fives[x, u, a, 0 if a else (u % 2) - (x % 2)] += w
        for (y, v, b), z in parts.items():
            if a + b > 4 or x + y > 7 or u + v > 7:
                continue
            for first, px in scores(x, y, a, b, p1).items():
                for second, py in scores(u, v, a, b, p2).items():
                    pair[x + y, u + v, a + b, second - first] += w * z * px * py
    # Use integer weights during convolution, dividing out the scale later.
    scale = lcm(*(w.denominator for w in pair.values()))
    return fives, {k: int(w * scale) for k, w in pair.items()}, scale


def results(p1, p2):
    prev, local, scale = count_local(p1, p2)
    for _stage in range(5):
        current = Counter()
        for (i, j, k, d), n in prev.items():
            for (u, v, w, g), weight in local.items():
                if i + u <= 7 and j + v <= 7 and k + w <= 4:
                    current[i + u, j + v, k + w, d + g] += n * weight
        prev = current
    gap = {d: n for (i, j, k, d), n in prev.items() if (i, j, k) == (7, 7, 4)}
    total = comb(44, 7) * comb(37, 7) * comb(30, 4) * scale**5
    assert sum(gap.values()) == total
    if p1 == p2:
        assert all(gap[-d] == n for d, n in gap.items())
    scores_n = {0: 1}
    rows = []
    for r in range(1, 6):
        new = Counter()
        for d, w in scores_n.items():
            for k, n in gap.items():
                new[d + k] += w * n
        scores_n = new
        if r in (1, 5):
            win = sum(n for d, n in new.items() if d > 0)
            tie = new[0]
            loss = sum(n for d, n in new.items() if d < 0)
            assert win + tie + loss == total**r
            mean = sum(d * n for d, n in new.items()) / total**r
            rows.append(
                {
                    "rounds": r,
                    "win": win / total**r,
                    "tie": tie / total**r,
                    "loss": loss / total**r,
                    "mean_saved": mean,
                    "total_weight": str(total**r),
                    "win_weight": str(win),
                    "tie_weight": str(tie),
                    "loss_weight": str(loss),
                }
            )
    return rows


@cache
def paired_round(copies=4, hand=7, center=4, pairs=5, policy="center", forgets=None):
    """Joint score gaps before and after changing A's policy on one physical deal.

    A changes from `policy` to hand pairs first. B always takes hand pairs first.
    Positive gaps mean A wins. Each value class is allocated to A, B, center and the
    undealt deck. A random policy multiplies every weight by one common factor.

    With `forgets`, A already takes hand pairs first but never sees one way to make ten:
    "pair" for one pair of values (the five are interchangeable), "fives" for 5 + 5.
    """
    assert forgets is None or policy == "hand"
    parts = {
        (x, u, a): comb(copies, x) * comb(copies - x, u) * comb(copies - x - u, a)
        for x, u, a in product(range(copies + 1), repeat=3)
        if x + u + a <= copies
    }
    local = Counter()
    blind = Counter()  # a pair of values that A never matches
    prev = Counter()
    for (x, u, a), w in parts.items():
        d = 0 if a else u % 2 - x % 2
        prev[x, u, a, (0 if a else u % 2) - x if forgets == "fives" else d, d] += w
        for (y, v, b), z in parts.items():
            if x + y > hand or u + v > hand or a + b > center:
                continue
            opponent = optimal(u, v, a, b)
            after = optimal(x, y, a, b)
            blind[x + y, u + v, a + b, opponent - x - y, opponent - after] += w * z
            for before, p in scores(x, y, a, b, policy).items():
                assert after <= before
                local[x + y, u + v, a + b, opponent - before, opponent - after] += w * z * p
    scale = lcm(*(w.denominator for w in local.values()))
    local = {k: int(w * scale) for k, w in local.items()}
    for stage in range(pairs):
        current = Counter()
        remaining = 2 * copies * (pairs - stage - 1)
        for (i, j, k, d, e), n in prev.items():
            for (u, v, w, g, h), weight in (
                blind if forgets == "pair" and stage == 0 else local
            ).items():
                ni, nj, nk = i + u, j + v, k + w
                if (
                    ni <= hand
                    and nj <= hand
                    and nk <= center
                    and ni + remaining >= hand
                    and nj + remaining >= hand
                    and nk + remaining >= center
                ):
                    current[ni, nj, nk, d + g, e + h] += n * weight
        prev = current
    gap = {(d, e): n for (i, j, k, d, e), n in prev.items() if (i, j, k) == (hand, hand, center)}
    deck = copies * (2 * pairs + 1)
    total = comb(deck, hand) * comb(deck - hand, hand) * comb(deck - 2 * hand, center)
    assert sum(gap.values()) == total * scale**pairs
    if policy == "random":
        common = gcd(*gap.values())
        gap = {k: n // common for k, n in gap.items()}
    return gap


def policy_change(rounds=5, policy="center", forgets=None):
    """Exact paired outcome changes, including ties, over fresh deals each round."""
    gap = paired_round(policy=policy, forgets=forgets)
    states = {(0, 0): 1}
    for _ in range(rounds):
        next_states = Counter()
        for (d, e), n in states.items():
            for (g, h), weight in gap.items():
                next_states[d + g, e + h] += n * weight
        states = next_states
    labels = {-1: "loss", 0: "tie", 1: "win"}
    changes = Counter()
    for (d, e), n in states.items():
        changes[labels[(d > 0) - (d < 0)] + " to " + labels[(e > 0) - (e < 0)]] += n
    total = sum(gap.values()) ** rounds
    assert sum(changes.values()) == total
    assert not any(changes[k] for k in ("win to loss", "win to tie", "tie to loss"))
    return {
        "rounds": rounds,
        "improved": sum(
            n for (d, e), n in states.items() if ((e > 0) - (e < 0)) > ((d > 0) - (d < 0))
        )
        / total,
        "total_weight": str(total),
        "weights": {k: str(v) for k, v in sorted(changes.items())},
        "probabilities": {k: v / total for k, v in sorted(changes.items())},
    }


if __name__ == "__main__":
    result = {opponent: results("hand", opponent) for opponent in ("hand", "center")}
    path = Path(__file__).with_name("printed_match.json")
    path.write_text(json.dumps(result, indent=2) + "\n")
    print(path)
