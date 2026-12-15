"""Exact checks of the independent race model in Hummert and Krause (2024).

These probabilities describe independent round winners with a fixed chance.
They do not establish that people playing Dobble follow that model.
Run ``python -m spot_it.source_checks`` to reproduce the source comparison.
"""

import json
import random
from collections import defaultdict
from fractions import Fraction
from math import comb, sqrt
from pathlib import Path

from spot_it.plane import projective_plane

# Frequency table from Hummert and Krause (2024), Tables II and III.
# Preserve the last game separately for the influence check.
CALLS = (38, 41, 43, 45, 45, 46, 48, 48, 53, 51)
RESULTS = Path(__file__).parent / "results" / "calls.json"


def race_lengths(cards: int, first: Fraction = Fraction(1, 2)) -> dict[int, Fraction]:
    """Rounds until either player wins ``cards`` times, with fixed independent odds."""
    return {
        cards + losses: comb(cards + losses - 1, losses)
        * (first**cards * (1 - first) ** losses + (1 - first) ** cards * first**losses)
        for losses in range(cards)
    }


def moments(dist: dict[int, Fraction]) -> tuple[Fraction, Fraction]:
    mean = sum((k * p for k, p in dist.items()), Fraction(0))
    variance = sum((p * (k - mean) ** 2 for k, p in dist.items()), Fraction(0))
    return mean, variance


def sum_tail(dist: dict[int, Fraction], games: int, limit: int) -> Fraction:
    """Exact lower tail of the sum of independent lengths."""
    totals = {0: Fraction(1)}
    for _ in range(games):
        updated = defaultdict(Fraction)
        for previous, mass in totals.items():
            for length, probability in dist.items():
                if previous + length <= limit:
                    updated[previous + length] += mass * probability
        totals = updated
    return sum(totals.values(), Fraction(0))


def repeat_windows(order: int) -> tuple[Fraction, Fraction]:
    """One repeated match and two adjacent repeated matches in a uniform card order."""
    cards = order * order + order + 1
    one = Fraction(order - 1, cards - 2)
    both = one * Fraction(order - 2, cards - 3)
    return one, both


def distinct_calls(order: int, calls: int) -> Fraction:
    """Mean number of symbols called in the first calls+1 cards of a shuffled plane."""
    cards = order**2 + order + 1
    if not 0 <= calls < cards:
        raise ValueError("a run of calls needs one more card than calls")
    # Mark the positions of the cards carrying one chosen symbol. The symbol
    # stays silent iff no two marked positions in the exposed prefix touch.
    silent = sum(
        comb(calls + 2 - k, k) * comb(cards - calls - 1, order + 1 - k)
        for k in range(min(order + 1, (calls + 2) // 2) + 1)
    )
    return cards * (1 - Fraction(silent, comb(cards, order + 1)))


def repeat_moments(order: int, calls: int) -> tuple[Fraction, Fraction]:
    """Exact moments of the repeat count, allowing overlap and sampling without replacement."""
    q = order
    cards = q**2 + q + 1
    if not 1 <= calls < cards or q < 2:
        raise ValueError("need at least one call and order two or more")
    p, adjacent = repeat_windows(q)
    # Given a repeating triple, q-2 other cards still carry its common symbol.
    # If the next triple shares one card, choose either that symbol or one of
    # the q other symbols on the shared card. For disjoint triples, among
    # all symbols 1 has lost three cards, 3q lost one, and the rest lost none.
    shared = p * Fraction(comb(q - 2, 2) + q * comb(q, 2), comb(cards - 3, 2))
    separate = p * Fraction(
        comb(q - 2, 3) + 3 * q * comb(q, 3) + (cards - 3 * q - 1) * comb(q + 1, 3),
        comb(cards - 3, 3),
    )
    n = calls - 1
    pairs = max(n - 1, 0) * adjacent + max(n - 2, 0) * shared + comb(max(n - 2, 0), 2) * separate
    mean = n * p
    return mean, mean + 2 * pairs - mean**2


def simulate(trials: int, seed: int) -> dict:
    """One trial shuffles independent games at the ten reported lengths."""
    rng = random.Random(seed)
    deck = projective_plane(7)
    matches = [[left & right for right in deck] for left in deck]
    cards = list(range(len(deck)))
    high = first_nine = 0
    for _ in range(trials):
        total = 0
        for length in CALLS:
            rng.shuffle(cards)
            repeats = sum(
                matches[cards[i - 1]][cards[i]] == matches[cards[i]][cards[i + 1]]
                for i in range(1, length)
            )
            total += repeats
        high += total >= 66
        first_nine += total - repeats >= 51
    return {
        "trials": trials,
        "seed": seed,
        "at_least_66": high,
        "first_nine_at_least_51": first_nine,
    }


def survey() -> dict:
    expected = sum(distinct_calls(7, m) for m in CALLS) / len(CALLS)
    means, variances = zip(*(repeat_moments(7, m) for m in CALLS), strict=True)
    return {
        "calls": list(CALLS),
        "mean_distinct": str(expected),
        "mean_repeats": str(sum(means)),
        "variance_repeats": str(sum(variances)),
        "simulation": simulate(100_000, 20261215),
    }


def main():
    lengths = race_lengths(28)
    mean, variance = moments(lengths)
    print(f"fair race: mean {float(mean):.6f}, variance {float(variance):.6f}")
    print(f"standard deviation {sqrt(variance):.6f} rounds")
    print(f"95% normal range for the mean of ten: ±{1.96 * sqrt(variance / 10):.6f}")
    print(f"P(total rounds in ten games <= 458): {float(sum_tail(lengths, 10, 458)):.10f}")
    one, both = repeat_windows(7)
    print(f"repeat in one window {one}; in two adjacent windows {both}")
    print(f"independence would give {one * one}; covariance {both - one * one}")
    results = survey()
    print(f"mean distinct calls: {float(Fraction(results['mean_distinct'])):.6f}")
    print(f"total repeats SD: {sqrt(Fraction(results['variance_repeats'])):.6f}")
    print(results["simulation"])
    RESULTS.write_text(json.dumps(results, indent=2) + "\n")


if __name__ == "__main__":
    main()
