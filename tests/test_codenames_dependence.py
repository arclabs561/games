"""Shared players can join games even when they change roles and partners."""

import json

import pytest

from codenames.c4_dependence import RESULTS, findings, player_components
from codenames.fetch import CACHE, SOURCES
from codenames.norms import Guess
from codenames.split import Turn


def test_shared_players_join_transitively_across_roles():
    def turn(game, giver, guesser):
        return Turn("test", 0, game, giver, guesser, Guess("sea", ("ship",), "ship"))

    data = (
        turn("1", "ann", "ben"),
        turn("2", "cy", "dee"),
        turn("3", "ben", "cy"),
        turn("4", "eve", "flo"),
        turn("1", "ben", "ann"),
    )
    groups = player_components(data)
    assert groups[0] == groups[1] == groups[2] == groups[4]
    assert groups[3] != groups[0]
    assert player_components(data[::-1]) == groups[::-1]
    assert player_components(()) == []


@pytest.mark.skipif(
    not all((CACHE / "cultural" / f).is_file() for f in SOURCES["cultural"].members.values()),
    reason="the pinned Cultural Codes files are not cached",
)
def test_saved_sensitivity_reproduces_the_original_comparison():
    computed = findings()
    assert computed == json.loads((RESULTS / "c4-dependence.json").read_text())
    original = json.loads((RESULTS / "c4.json").read_text())["guess"]["h_guess"]
    pair = computed["games"]["paired_gain"]
    assert round(pair["mean"], 5) == original["mean"]
    assert [round(v, 5) for v in pair["ci"]] == original["ci"]
    assert sum(computed["component_sizes"]) == computed["turns"]
    assert computed["full_board"]["gpt_hits"] + computed["reduced_board"]["gpt_hits"] == 358
