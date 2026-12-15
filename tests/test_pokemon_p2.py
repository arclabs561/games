"""Archived P2 analysis: team orientation, fixed selection, and reported effects."""

import json
from fractions import Fraction

import numpy as np
import pytest

from pokemon import p2, p2_archive, p2_transfer, teams


def test_exploitability_orientation_and_ties():
    matrix = [[Fraction(0), Fraction(1)], [Fraction(-1), Fraction(0)]]
    sigma = [Fraction(1, 4), Fraction(3, 4)]
    assert p2.exploitability(matrix, sigma) == (Fraction(3, 4), 0)
    assert (np.array([1.0]) @ p2.against([(0, 1)], np.array([0.25, 0.75]), 2).T).tolist() == [
        0.75,
        -0.25,
    ]


def test_archive_counts_alternating_sides_and_rejects_duplicates():
    a = {
        "key": "p2-test-0-1-0",
        "winner": "p1",
        "turns": 3,
        "limited": False,
        "switches": {"p1": 2, "p2": 1},
        "errors": 0,
        "stat_problems": [],
        "checks": {"agree": 1},
    }
    b = dict(a, key="p2-test-0-1-1", winner="p2")
    rows, _, _ = p2_archive.counts([{"battles": [a, b]}])
    assert rows["0-1"]["wins"] == 2
    assert rows["0-1"]["switches_i"] == 3
    with pytest.raises(ValueError, match="duplicate"):
        p2_archive.counts([{"battles": [a, a]}])


def test_archived_primary_point_estimates_and_sample_sizes():
    result = json.loads(p2.OUT.read_text())
    sigma = p2.published_sigma()
    for arm, field in [("replicate", "eps_Dprime_sigma_D"), ("switch", "eps_S_sigma_D")]:
        summary = p2.load(f"p2-{arm}")
        assert summary is not None, arm
        assert len(summary["pairs"]) == 1953
        assert all(r["games"] == 40 for r in summary["pairs"].values())
        value, _ = p2.exploitability(teams.pair_matrix(summary, 63, "wins"), sigma)
        assert round(float(value), 6) == result["primary"][field]
    switch = p2.load("p2-switch")
    assert switch is not None and switch["damage_checks"]["differ"] == 5
    strength = p2.load("p2-strength")
    assert strength is not None
    assert sum(r["wins"] for r in strength["pairs"].values()) == 1349
    assert sum(r["games"] for r in strength["pairs"].values()) == 2520


def test_fixed_challenger_results_reproduce():
    result = p2_transfer.run()
    assert result == json.loads(p2_transfer.OUT.read_text())
    assert result["challenger"] == 2
    assert result["selection_score"] == 0.775814
    assert result["arms"]["replicate"]["score"] == 0.751846
    assert result["switch_minus_replicate"]["interval"][0] < 0
    assert result["switch_minus_replicate"]["interval"][1] > 0


def test_flagged_matches_have_zero_weight_even_if_every_outcome_changes():
    audit = json.loads((p2.RESULTS / "p2-provenance.json").read_text())
    flagged = audit["arms"]["switch"]["flagged_battles"]
    assert len(flagged) == 5
    pairs = {tuple(map(int, b["key"].rsplit("-", 3)[1:3])) for b in flagged}
    assert pairs == {(11, 62), (34, 60)}
    sigma = p2.published_sigma()
    challenger = json.loads(p2_transfer.OUT.read_text())["challenger"]
    # Changing M[i,j] affects only team i's payoff against j, and vice versa.
    # Both coefficients are zero even if all 40 battles in either pair change.
    for i, j in pairs:
        assert sigma[i] == sigma[j] == 0
        assert challenger not in (i, j)
    weights = p2.against(sorted(pairs), np.array(list(map(float, sigma))))
    assert np.count_nonzero(weights) == 0
