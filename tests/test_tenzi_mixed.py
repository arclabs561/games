"""Exact transitions checked by rolling fresh dice one at a time."""

from collections import Counter
from fractions import Fraction
from functools import cache

import pytest

from tenzi import mixed, optimal


def single_die_rows(faces):
    """Independent of compositions, factorial weights and optimal.outcomes."""
    scale = faces**10

    @cache
    def row(keep):
        if sum(keep) == 10:
            return tuple(scale * int(i == keep[0]) for i in range(11))
        total = [0] * 11
        for count, multiplicity in Counter(keep + (0,) * (faces - len(keep))).items():
            after = list(keep)
            if count:
                after.remove(count)
            after.append(count + 1)
            for i, ways in enumerate(row(tuple(sorted(after, reverse=True)))):
                total[i] += multiplicity * ways
        assert all(v % faces == 0 for v in total)
        return tuple(v // faces for v in total)

    return row


@pytest.mark.parametrize("faces", [8, 9, 10])
def test_multinomial_rows_match_individual_die_rolls(faces):
    independent = single_die_rows(faces)
    for keep, weights in mixed.transitions(faces).items():
        assert sum(weights) == faces**10
        assert weights == independent(keep)


def test_eight_faces_need_the_second_roll():
    with pytest.raises(AssertionError, match="action"):
        optimal.check_convex_certificate(10, 8)
    checked = optimal.check_convex_certificate(10, 8, two_step=True)
    assert checked == {
        "keeps": 96,
        "hinges": 10,
        "monotone_checks": 100,
        "convex_checks": 90,
        "action_checks": 960,
        "last_roll_checks": 96,
    }
    row = single_die_rows(8)
    one, two = row((2,)), row((2, 2))
    assert sum(i * w for i, w in enumerate(two)) > sum(i * w for i, w in enumerate(one))
    assert sum(two[3:]) > sum(one[3:])
    assert sum(two[5:]) < sum(one[5:])
    # Reconstruct the finite premise with integer matrix multiplication,
    # using only the independent single-die rows above.
    pure = [row(())] + [row((k,)) for k in range(1, 11)]
    for j in range(10):
        hinge = [max(k - j, 0) for k in range(11)]
        continued = [sum(w * h for w, h in zip(r, hinge, strict=True)) for r in pure]
        assert all(continued[k] <= continued[k + 1] for k in range(10))
        assert all(continued[k] + continued[k + 2] >= 2 * continued[k + 1] for k in range(9))
        for keep in mixed.transitions(8):
            largest = max(keep, default=0)
            difference = [a - b for a, b in zip(pure[largest], row(keep), strict=True)]
            assert sum(w * v for w, v in zip(difference, continued, strict=True)) >= 0
            assert difference[-1] >= 0  # One-roll base.


def test_two_step_certificate_rejects_a_false_transition(monkeypatch):
    real = optimal.outcomes

    def changed(keep, dice, faces):
        # Still a probability distribution, but this fabricated action wins
        # immediately and must invalidate the dominance proof.
        return {(dice,): Fraction(1)} if keep == (2, 2) else real(keep, dice, faces)

    monkeypatch.setattr(optimal, "outcomes", changed)
    with pytest.raises(AssertionError, match="action"):
        optimal.check_convex_certificate(10, 8, two_step=True)


@pytest.mark.parametrize(("faces", "horizon"), [(9, 15), (10, 10)])
def test_first_reversal_matches_full_optimization(faces, horizon):
    result = mixed.deadline_example(faces, horizon)
    before, after = (result["chances"][str(t)] for t in [horizon - 1, horizon])
    assert Fraction(before["one_pair_exact"]) > Fraction(before["two_pairs_exact"])
    assert Fraction(after["one_pair_exact"]) < Fraction(after["two_pairs_exact"])
    # The existing optimizer chooses among every legal keep after EVERY roll,
    # rather than evaluating only the switching continuation used by mixed.py.
    _, exceptions = optimal.by_turn(10, faces, any_dice=True, within=Fraction(1, 3))
    assert exceptions[0][0] == horizon
    assert (horizon, mixed.ROLL, [(2, 2)]) in exceptions
    if faces == 10:
        assert sum(t == horizon for t, _, _ in exceptions) == 4


def test_no_general_certificate_for_the_counterexample():
    with pytest.raises(AssertionError, match="action"):
        optimal.check_convex_certificate(10, 10, two_step=True)
