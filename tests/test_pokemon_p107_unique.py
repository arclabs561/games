"""Unique-team tie selection preserves the two-team control."""

import pytest

from pokemon.p101_selection import rank
from pokemon.p107_unique import winner


def test_duplicate_cannot_gain_an_extra_tie_position():
    teams = [[dict(species="A")], [dict(species="B")]]
    for i in range(100):
        scores = {"0": [3, 4], "1": [4, 3], "2": [3, 4]}
        assert winner([*teams, teams[0]], scores, str(i)) == rank([0, 1], scores, str(i))[0]


def test_distinct_teams_preserve_original_ranking():
    teams = [[dict(species=x)] for x in "ABC"]
    scores = {str(i): [2, 3] for i in range(3)}
    assert winner(teams, scores, "same") == rank([0, 1, 2], scores, "same")[0]
    with pytest.raises(ValueError, match="inconsistent"):
        winner([teams[0], teams[0]], {"0": [1], "1": [2]}, "bad")
