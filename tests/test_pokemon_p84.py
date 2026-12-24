from fractions import Fraction

import numpy as np
import pytest

from pokemon.p84 import analyze, evaluate, train


def test_species_preferences_use_centered_scores_and_exact_ties():
    block = (np.array([[0, 1, 2]]), np.array([[12, 12, 6, 6, 0, 0]]))
    rule = train([block])
    assert rule == {0: Fraction(6), 1: Fraction(0), 2: Fraction(-6)}
    result = evaluate(rule, *block)
    assert result["gain"] == 6
    assert result["seven"] == pytest.approx(2 / 3)
    assert result["above"] == 1
    assert evaluate({}, *block)["gain"] == 0
    assert evaluate({}, *block)["ties"] == 1


def test_equal_fractions_average_tied_actions():
    block = (np.array([[0, 1, 2]]), np.array([[2, 4, 6, 8, 10, 12]]))
    rule = {0: Fraction(1, 3), 1: Fraction(2, 6), 2: Fraction(-1)}
    result = evaluate(rule, *block)
    assert result["selected"] == 5
    assert result["gain"] == -2
    assert result["below"] == 1


def test_holdout_cannot_change_the_fitted_rules():
    trainblock = (np.array([[0, 1, 2]]), np.array([[12, 12, 6, 6, 0, 0]]))
    testblock = (np.array([[0, 1, 2]]), np.array([[0, 0, 6, 6, 12, 12]]))
    result = analyze([trainblock] * 40 + [testblock] * 24)
    assert result["primary"]["mean"] == -6
    assert result["primary"]["interval"] == [-6, -6]
    assert result["rule_gains"] == [-6] * 5
    assert result["hindsight_mean"] == 12
    assert result["improved_blocks"] == 0
    assert result["counts"]["below"] == 120
    assert result["rules"][0]["0"] == [6, 1]


def test_reject_incomplete_or_invalid_input():
    with pytest.raises(ValueError):
        analyze([])
    with pytest.raises(ValueError):
        train([(np.array([[1, 1, 2]]), np.zeros((1, 6), dtype=int))])
