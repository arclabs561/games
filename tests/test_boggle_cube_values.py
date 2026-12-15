"""Cube comparisons retain shared-board covariance and cover selected rankings."""

import json
from math import comb, sqrt
from statistics import NormalDist

import numpy as np
import pytest

from boggle.cube_values import HERE, comparisons, report


def test_pairing_cancels_shared_board_difficulty():
    # Huge changes shared by both cubes leave paired differences 0, 1, 2.
    x = np.array([[100, 100], [200, 199], [300, 298]])
    result = comparisons(x)
    pair = result["pairs"][0]
    assert pair["mean"] == 1
    assert pair["standard_error"] == pytest.approx(1 / sqrt(3))
    assert pair["first_higher"] == 2 and pair["equal"] == 1
    adjusted = comparisons(x + np.array([10000, -1000, 70])[:, None])
    assert adjusted["pairs"] == result["pairs"]
    assert adjusted["ranks"] == result["ranks"]


def test_all_pairs_are_in_the_family_even_after_selecting_a_winner():
    x = np.array([[20, 10, 0], [20, 10, 0], [21, 10, 0]])
    result = comparisons(x)
    assert len(result["pairs"]) == comb(3, 2)
    assert result["z"] == NormalDist().inv_cdf(1 - 0.05 / (2 * comb(3, 2)))
    assert result["ranks"] == [[1, 1], [2, 2], [3, 3]]
    assert result["resolved"] == 3
    assert comparisons(x[:, ::-1])["ranks"] == result["ranks"][::-1]
    # No test rejects a tied pair. A rank range cannot assert equality either.
    assert comparisons([[5, 5, 5], [7, 7, 7]])["ranks"] == [[1, 3]] * 3


def test_seeded_record_is_current():
    saved = json.loads((HERE / "results/cube-values.json").read_text())
    assert json.loads(json.dumps(report())) == saved
    assert saved["resolved"] == 101
    assert saved["ranks"][0] == saved["ranks"][12] == [1, 2]
    assert saved["ranks"][14] == [16, 16]
