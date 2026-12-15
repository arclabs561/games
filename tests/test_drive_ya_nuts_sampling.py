"""Check the sampling denominators, including a hand-counted population."""

import json
from pathlib import Path

from drive_ya_nuts.sampling import findings, populations


def test_three_boxes_by_hand():
    # A is impossible, B has one arrangement, C has two: tickets B, C, C.
    assert populations({0: 1, 1: 1, 2: 1}) == {
        "unique": 1,
        "all_sets": 3,
        "solvable_sets": 2,
        "solved_arrangements": 3,
    }


def test_exact_table_reweighting():
    result = findings()
    assert result == json.loads(
        (Path(__file__).parents[1] / "drive_ya_nuts/sampling.json").read_text()
    )
    assert result == {
        "unique": 3180020160,
        "all_sets": 59487568920,
        "solvable_sets": 4048011480,
        "solved_arrangements": 5220000960,
    }
    assert result["solved_arrangements"] == 120 * 43500008
