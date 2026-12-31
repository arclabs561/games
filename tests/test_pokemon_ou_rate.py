from typing import Any

import numpy as np
import pytest

from pokemon.ou import rate


def won(gap, games=4000):
    p = rate.expected(gap)
    half = 1.96 * np.sqrt(p * (1 - p) / games)
    return p, p - half, p + half


def test_the_numbers_give_back_the_players_that_made_the_matches():
    # Every pair but one met. The points come from Elo's own rule: 200 points win 76%.
    assert rate.expected(200) == pytest.approx(0.76, abs=0.001)
    true = {"a": 1700, "b": 1600, "c": 1500, "d": 1320}
    met = [("a", "b"), ("b", "c"), ("c", "d"), ("a", "c"), ("b", "d")]
    matches: list[Any] = [[x, y, *won(true[x] - true[y])] for x, y in met]
    names, points, cov, extra = rate.rate(matches, "c")
    assert names == ["a", "b", "c", "d"] and extra == 0
    assert points == pytest.approx([1700, 1600, 1500, 1320], abs=0.5)
    # a and d never met. Their difference is the least sure of all.
    assert rate.better(names, points, cov, "a", "d")[0] == pytest.approx(380, abs=1)
    # The order of the matches and who is written first change nothing.
    turned = [[y, x, 1 - p, 1 - high, 1 - low] for x, y, p, low, high in reversed(matches)]
    assert rate.rate(turned, "c")[1] == pytest.approx(points)


def test_a_circle_of_wins_is_reported_and_not_hidden():
    circle = [
        ["rock", "scissors", *won(100)],
        ["scissors", "paper", *won(100)],
        ["paper", "rock", *won(100)],
    ]
    names, points, cov, extra = rate.rate(circle, "rock")
    assert points == pytest.approx([1500] * 3, abs=0.5) and extra > 60
    plain = rate.rate([[x, y, *won(0)] for x, y, *_ in circle], "rock")
    assert cov[1, 1] + cov[2, 2] > 20 * (plain[2][1, 1] + plain[2][2, 2])


def test_players_without_a_common_opponent_are_refused():
    with pytest.raises(ValueError, match="far"):
        rate.rate([["a", "b", *won(10)], ["far", "away", *won(10)]])


def test_a_player_that_won_every_battle_still_gets_a_number():
    names, points, cov, _ = rate.rate([["a", "b", 1.0, 1.0, 1.0], ["b", "c", *won(0)]], "c")
    assert np.isfinite(points).all() and points[0] > 2000
