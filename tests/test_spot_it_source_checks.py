"""Verify the published-model audit by enumerating plays and actual cards."""

from collections import Counter
from fractions import Fraction
from itertools import permutations, product

from spot_it.plane import projective_plane
from spot_it.source_checks import moments, race_lengths, repeat_windows, sum_tail


def test_race_formula_against_all_small_games():
    for cards in range(1, 5):
        observed = Counter()
        # Enumerate all equal-probability full coin strings, including unused suffixes.
        for sequence in product((0, 1), repeat=2 * cards - 1):
            wins = [0, 0]
            for length, winner in enumerate(sequence, 1):
                wins[winner] += 1
                if wins[winner] == cards:
                    observed[length] += 1
                    break
        assert race_lengths(cards) == {
            k: Fraction(v, 2 ** (2 * cards - 1)) for k, v in observed.items()
        }


def test_reported_spread_is_incompatible_with_the_published_model():
    dist = race_lengths(28)
    assert sum(dist.values()) == 1
    mean, variance = moments(dist)
    assert 50.05 < mean < 50.06
    assert 14.72 < variance < 14.73
    assert variance <= Fraction((55 - 28) ** 2, 4) < Fraction("22.72") ** 2
    tail = sum_tail(dist, 10, 458)
    assert Fraction(77, 100000) < tail < Fraction(78, 100000)


def test_sum_tail_against_enumerated_lengths():
    dist = race_lengths(3, Fraction(2, 3))
    for limit in range(6, 11):
        expected = sum(
            (pa * pb for a, pa in dist.items() for b, pb in dist.items() if a + b <= limit),
            Fraction(0),
        )
        assert sum_tail(dist, 2, limit) == expected


def test_overlapping_repeat_windows_are_dependent():
    for order in (2, 3):
        deck = projective_plane(order)
        one = both = total = 0
        for a, b, c, d in permutations(deck, 4):
            first, second = bool(a & b & c), bool(b & c & d)
            total += 1
            one += first
            both += first and second
        assert repeat_windows(order) == (Fraction(one, total), Fraction(both, total))
    probability, joint = repeat_windows(7)
    assert probability == Fraction(6, 55) and joint == Fraction(1, 99)
    assert joint != probability**2


def test_every_fano_shuffle_and_prefix():
    from spot_it.source_checks import distinct_calls, repeat_moments

    repeats = [Counter() for _ in range(7)]
    distinct = Counter()
    total = 0
    for deck in permutations(projective_plane(2)):
        total += 1
        previous = None
        called = set()
        same = 0
        for n, (left, right) in enumerate(zip(deck, deck[1:], strict=False), 1):
            (animal,) = left & right
            same += animal == previous
            previous = animal
            called.add(animal)
            repeats[n][same] += 1
            distinct[n] += len(called)
    assert total == 5040
    for n in range(1, 7):
        distribution = {k: Fraction(v, total) for k, v in repeats[n].items()}
        assert moments(distribution) == repeat_moments(2, n)
        assert Fraction(distinct[n], total) == distinct_calls(2, n)


def test_ten_game_summary():
    import json

    from spot_it.source_checks import RESULTS, survey

    stats = survey()
    assert stats == json.loads(RESULTS.read_text())
    assert sum(stats["calls"]) == 458 and len(stats["calls"]) == 10
    assert Fraction(stats["mean_repeats"]) == 448 * Fraction(6, 55)
    assert 6.47**2 < Fraction(stats["variance_repeats"]) < 6.48**2
    assert 33.17 < Fraction(stats["mean_distinct"]) < 33.18
