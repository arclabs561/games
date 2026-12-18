"""Compare constant-clock races with explicit pairs of finish times."""

from collections import Counter, defaultdict
from fractions import Fraction
from itertools import product
from math import comb

import pytest

from tenzi import speed, tenzi


def test_four_matches_leave_five_possible_faces_on_each_of_six_dice():
    largest = Counter(max(4, max(Counter(r).values())) for r in product(range(5), repeat=6))
    assert largest == {4: 15500, 5: 120, 6: 5}
    assert speed.after_inspection(4) == {m: Fraction(n, 5**6) for m, n in largest.items()}


def test_paying_to_inspect_changes_the_best_rule():
    rules = speed.inspection_means()
    assert len(rules) == 8
    assert rules[()] == (tenzi.expected_turns(), 0)
    assert rules[2, 3, 4][0] == tenzi.expected_turns(tenzi.reroll_switching)
    costs = {rule: r + s / 10 for rule, (r, s) in rules.items()}
    assert min(costs, key=costs.__getitem__) == (2, 3)
    assert costs[2, 3] < costs[()] < costs[2, 3, 4]
    # Once four match, one more check can help only by saving rolls at five or six.
    e = tenzi.turns_left()
    saving = (120 * (e[4] - e[5]) + 5 * (e[4] - e[6])) / 5**6
    roll_diff = rules[2, 3][0] - rules[2, 3, 4][0]
    scan_diff = rules[2, 3, 4][1] - rules[2, 3][1]
    assert saving == roll_diff / scan_diff
    assert 7 < 1000 * saving < 8


def test_one_look_values_are_the_exact_policy_boundaries():
    rules = speed.inspection_means()
    prices = speed.inspection_values()
    assert 0 < prices[4] < prices[3] < prices[2]
    # Each rule's mean time is affine in price, so checking both ends suffices.
    # Beyond the last crossing, never looking has zero slope and all others rise.
    assert min(r for r, _ in rules.values()) == rules[2, 3, 4][0]
    assert [key for key, (_, scans) in rules.items() if scans == 0] == [()]
    for k, price in prices.items():
        costs = {rule: r + price * s for rule, (r, s) in rules.items()}
        winners = {rule for rule, time in costs.items() if time == min(costs.values())}
        assert winners == {tuple(range(2, k)), tuple(range(2, k + 1))}


@pytest.mark.parametrize("rate", [Fraction(1, 2), Fraction(2, 3), Fraction(1), Fraction(3, 2)])
def test_speed_matches_pairs_with_missing_tail(rate):
    first = {1: Fraction(1, 4), 2: Fraction(1, 3), 4: Fraction(1, 6)}
    second = {1: Fraction(1, 5), 3: Fraction(1, 2)}
    expected = dict(win=Fraction(0), tie=Fraction(0), loss=Fraction(0))
    for a, p in first.items():
        for b, q in second.items():
            outcome = "win" if Fraction(a, 1) / rate < b else "tie" if a == b * rate else "loss"
            expected[outcome] += p * q
    got = speed.race(first, second, rate)
    assert all(got[k] == v for k, v in expected.items())
    assert got["half_credit"] == expected["win"] + expected["tie"] / 2
    assert sum(expected.values()) + got["omitted"] == 1
    reverse = speed.race(second, first, 1 / rate)
    assert got["win"] == reverse["loss"] and got["tie"] == reverse["tie"]


def test_without_checks_variable_clock_is_a_binomial_mixture():
    # First roll included. Condition on the number of rolls, then count slow rolls.
    turns = tenzi.turn_distribution(8)
    by_tick: defaultdict[int, Fraction] = defaultdict(Fraction)
    for n, p in turns.items():
        for slow in range(n + 1):
            by_tick[9 * n + 2 * slow] += p * Fraction(comb(n, slow), 2**n)
    assert speed.inspection_finishes((), 8, varying=True) == by_tick
    assert speed.inspection_finishes((), 8, varying=False) == {10 * n: p for n, p in turns.items()}


def test_checks_cost_a_tick_even_when_the_face_does_not_change():
    fixed = speed.inspection_finishes((2, 3), 3, varying=False)
    # Finishing on roll three after one paid look means the second roll left two
    # or three matches. Count the other dice by face rather than by time.
    p = Fraction()
    first = tenzi.first_roll()
    for m in (2, 3):
        for counts in tenzi.compositions(10 - m, 6):
            if m + counts[0] > 3:
                continue
            ways = 1
            remaining = 10 - m
            for count in counts:
                ways *= comb(remaining, count)
                remaining -= count
            kept = max(m + counts[0], *counts[1:])
            p += first[m] * Fraction(ways, 6 ** (20 - m - kept))
    assert fixed[31] == p
    assert set(fixed) == {10, 20, 30, 31}
    for varying in (False, True):
        actual = speed.inspection_finishes((2, 3, 4), 8, varying=varying)
        assert sum(actual.values()) == sum(
            tenzi.turn_distribution(8, tenzi.reroll_switching).values()
        )


def test_best_racing_rule_depends_on_the_clock():
    import json
    from pathlib import Path

    record = json.loads(Path(speed.__file__).with_name("results.json").read_text())
    race = record["speed"]["inspection_races"]
    for clock, best in (("fixed", "2"), ("varying", "23")):
        rows = race[clock]
        assert len(rows) == 8
        for rule, row in rows.items():
            low = row["score"]
            high = low + row["omitted"]
            assert row["win"] + row["tie"] / 2 == pytest.approx(low)
            assert row["win"] + row["tie"] + row["loss"] + row["omitted"] == pytest.approx(1)
            assert 0 <= row["omitted"] < 4e-8
            assert f"{100 * low:.3f}" == f"{100 * high:.3f}"
            if rule != best:
                assert high < rows[best]["score"]
    assert race["fixed"]["23"]["score"] + race["fixed"]["23"]["omitted"] < 0.5
    assert race["varying"]["23"]["score"] > 0.5
    fixed = race["fixed"]
    assert fixed["23"]["win"] > fixed["never"]["win"] + fixed["never"]["omitted"]
    assert fixed["23"]["loss"] > fixed["never"]["loss"] + fixed["never"]["omitted"]
    assert fixed["23"]["loss"] > fixed["23"]["win"] + fixed["23"]["omitted"]


def test_full_jump_and_half_credit_at_a_rational_speed():
    d = {1: Fraction(1, 2), 2: Fraction(1, 3), 3: Fraction(1, 6)}
    for rate in (Fraction(1), Fraction(3, 2)):
        center = speed.race(d, d, rate)
        left = speed.race(d, d, rate - Fraction(1, 1000))
        right = speed.race(d, d, rate + Fraction(1, 1000))
        assert right["win"] - left["win"] == center["tie"]
        assert 2 * center["half_credit"] == right["win"] + left["win"]
    assert speed.race(d, d, Fraction(1))["half_credit"] == Fraction(1, 2)


def test_rate_must_be_positive():
    with pytest.raises(ValueError, match="positive"):
        speed.race({1: Fraction(1)}, {1: Fraction(1)}, Fraction(0))
