"""Fixed-prior and retention comparisons, checked on small independent cases."""

import json
from pathlib import Path

import numpy as np
import pytest

from chess_ratings import calibrate as cal
from chess_ratings.calibration import prior_comparison
from chess_ratings.trajectories import implied_deviation, sensitivity, summarize


def test_uncertain_opponent_changes_the_same_observed_win_verdict():
    # The same +30 against 1500 is consistent with either side of the 110 cutoff.
    low = implied_deviation(30, 1500, 1500, 1, True, 60)
    high = implied_deviation(30, 1500, 1500, 1, True, 200)
    assert low is not None and low < 110
    assert high is not None and high > 110


def test_retention_changes_who_counts_not_the_inferred_game():
    rows = [
        ("short", 1500, 30, 1500, 1, True, 1),
        ("long", 1500, 30, 1500, 1, True, 1),
        ("long", 1530, 30, 1530, 1, True, 2),
    ]
    assert summarize(rows, minimum_games=1)["first_game_below_110"]["players"] == 2
    assert summarize(rows, minimum_games=2)["first_game_below_110"]["players"] == 1
    assert summarize(rows, minimum_games=1, opponent_rd=200)["first_game_below_110"]["players"] == 0


def test_prior_only_ignores_moves_and_pairing_is_preserved():
    # Flat prior over the 27 equal-width cells: mean 1700, interval width .95*2700.
    prior = {"180+0": np.zeros(len(cal.GRID))}
    arm = cal.Arm("moves", prior=prior)
    records = [
        cal.Record(
            1700,
            "1400-1800",
            "same game",
            0,
            "180+0",
            (-(((cal.GRID - 1700) / 100) ** 2))[None, :],
            np.array([0]),
            np.array([1]),
        )
        for _ in range(2)
    ]
    result = prior_comparison(arm, records, resamples=20)
    baseline = result["all"]["prior_only"]
    assert baseline["median_width"] == pytest.approx(0.95 * 2700)
    assert baseline["mae"] == pytest.approx(0)
    assert result["all"]["games"] == 1
    assert result["all"]["mae_gain_interval"] == pytest.approx([0, 0], abs=1e-9)
    records[0].logp = (-(((cal.GRID - 2400) / 100) ** 2))[None, :]
    changed = prior_comparison(arm, records, resamples=20)["all"]
    assert changed["prior_only"] == baseline
    assert changed["mae_gain_from_moves"] < -300
    assert changed["mae_gain_interval"][0] == changed["mae_gain_interval"][1]


def test_committed_sensitivity_matches_inputs():
    result = sensitivity()
    path = Path(__file__).parents[1] / "chess_ratings/results/sensitivity.json"
    saved = json.loads(path.read_text())
    # Normalizing the priors can change the last few bits of a rating.
    priors = result.pop("prior_only")
    expected = saved.pop("prior_only")
    assert result == saved
    assert priors.keys() == expected.keys()
    for clock, values in expected.items():
        assert priors[clock] == pytest.approx(values, rel=0, abs=1e-10)
    assert result["retention"]["share_at_least_30"] == pytest.approx(963 / 18285)
    for entry in result["equal_rating_opponent_rd"].values():
        assert entry["games"] == entry["without_color_advantage"]
