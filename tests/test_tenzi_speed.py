"""Compare constant-clock races with explicit pairs of finish times."""

from fractions import Fraction

import pytest

from tenzi import speed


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
