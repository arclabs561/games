"""The elapsed-time example against individual games and independent recurrences."""

import json
from dataclasses import replace
from itertools import product
from math import sqrt

import pytest

from chess_ratings import calendar
from chess_ratings.glicko import NEW, PERIODS_PER_DAY, SCALE, Glicko, lichess_game, live


def test_report_repeats_every_win_draw_loss_record():
    result = calendar.findings()
    assert json.loads(calendar.RESULTS.read_text()) == json.loads(json.dumps(result))
    daily, weekly = result["all_records"]
    assert daily["first_crossing"] == {10: 59049}
    assert weekly["first_crossing"] == {11: 177147}
    assert daily["uncrossed"] == weekly["uncrossed"] == 0
    assert 7.9 < daily["hours_until_return"][0] < daily["hours_until_return"][1] < 8.2
    assert 8.8 < weekly["hours_until_return"][0] < weekly["hours_until_return"][1] < 10.3


@pytest.mark.parametrize("gap", [0.0, 1.0, 7.0, 25.0])
def test_enumeration_counts_full_records_without_an_early_crossing(gap):
    result = calendar.first_crossings(gap, 4)
    # Independently replay all 81 full records with the production two-player rule.
    for scores in product((0.0, 0.5, 1.0), repeat=4):
        player = NEW
        for game, score in enumerate(scores):
            opponent = Glicko(player.rating, 60, 0.06)
            players = (player, opponent) if game % 2 == 0 else (opponent, player)
            times = (0.0 if game == 0 else gap, 0.0)
            if game % 2:
                times = times[::-1]
            player = lichess_game(*players, score if game % 2 == 0 else 1 - score, times)[game % 2]
            assert player.provisional
    assert result["first_crossing"] == {} and result["uncrossed"] == 81


def test_return_is_the_inactivity_crossing_without_any_change_to_rating():
    player = NEW
    for game in range(10):
        player = calendar.play(player, float(game % 2 == 0), game, 1)
    days = calendar.days_until_provisional(player)
    assert not live(player, days - 1e-6).provisional
    assert live(player, days + 1e-6).provisional
    assert live(player, days).rating == player.rating
    assert live(player, days).deviation == pytest.approx(110)


@pytest.mark.parametrize("gap", [7.0, 21.0, 25.0, 30.0])
def test_fixed_volatility_limit_is_a_fixed_point_of_the_production_rule(gap):
    result = calendar.fixed_volatility(gap)
    player = Glicko(1500, result["postgame_limit_without_floor"], 0.09)
    after = calendar.play(player, 1.0, 2, gap)
    assert after.deviation == pytest.approx(player.deviation)
    assert live(player, gap).deviation == pytest.approx(result["pregame_limit_without_floor"])
    # Iterate from the initial state, deliberately undoing volatility adaptation.
    player = NEW
    for game in range(1000):
        player = replace(calendar.play(player, 0.5, game, gap), volatility=0.09)
    assert player.deviation == pytest.approx(result["postgame_limit_without_floor"])


def test_critical_gaps_balance_the_information_gain_at_110():
    result = calendar.fixed_volatility(1)
    for name, after_gap in (("max_gap_to_cross", True), ("max_gap_to_stay_below", False)):
        gap = result[name]
        before = Glicko(1500, 110, 0.09)
        if not after_gap:
            rd = sqrt(110**2 - PERIODS_PER_DAY * gap * (0.09 * SCALE) ** 2)
            before = replace(before, deviation=rd)
        after = calendar.play(before, 0.5, 2, gap)
        target = 110 if after_gap else before.deviation
        assert after.deviation == pytest.approx(target)
    assert result["max_gap_to_stay_below"] < 21 < result["max_gap_to_cross"] < 25


def test_volatility_adaptation_changes_the_long_gap_answer():
    assert calendar.fixed_volatility(25)["postgame_limit_without_floor"] > 110
    draws = calendar.repeated_record(25, (0.5,))
    decisive = calendar.repeated_record(25, (1, 0))
    assert (draws["game"], decisive["game"]) == (37, 158)
    assert draws["volatility"] < 0.09 and decisive["volatility"] < 0.09
