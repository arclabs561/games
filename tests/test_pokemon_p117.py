"""P117 preserves proposals while replacing every evaluation schedule."""

from copy import deepcopy

import pytest

from pokemon.p117 import interval, proposals, report


def test_proposals_are_exact_and_ignore_previous_outcomes():
    pool = {"direct_ranking": [8, 2, 6, 7, *[i for i in range(24) if i not in (8, 2, 6, 7)]]}
    previous = {
        "arms": {
            "uniform": {"picks": [0, 1, 2, 3], "test": [70, 70]},
            "relaxed": {"picks": [4, 5, 6, 7], "test": [0, 0]},
        }
    }
    expected = {"uniform": [0, 1, 2, 3], "relaxed": [4, 5, 6, 7], "direct": [8, 2, 6, 7]}
    assert proposals(pool, previous) == expected
    changed = deepcopy(previous)
    changed["arms"]["relaxed"]["test"] = [70, 70]
    assert proposals(pool, changed) == expected
    changed["arms"]["relaxed"]["picks"] = [4, 4, 6, 7]
    with pytest.raises(ValueError):
        proposals(pool, changed)


def test_paired_group_interval_and_incomplete_report():
    assert interval([[3.0] * 5] * 12)["interval"] == [3.0, 3.0]
    varying = interval([[float(g)] * 5 for g in range(12)])
    assert varying["interval"][0] < 5.5 < varying["interval"][1]
    with pytest.raises(ValueError):
        report({"rows": []})
