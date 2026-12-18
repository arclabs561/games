"""Shared players can join games even when they change roles and partners."""

import json

import pytest

from codenames.c4_dependence import RESULTS, findings, player_components, response_lookup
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


def test_lookup_counts_only_legal_replies_and_filters_both_roles():
    def turn(pick, *, clue="sea", words=("ship", "wave", "salt"), players=("ada", "ben")):
        giver, guesser = players
        return Turn("test", 0, "game", giver, guesser, Guess(clue, words, pick))

    train = (
        turn("ship"),
        turn("ship", players=("dee", "eve")),
        turn("ship", players=("flo", "cy")),
        turn("wave"),
        turn("salt", clue="pepper"),
    )
    test = tuple(
        turn(pick, words=words, players=("cy", "dee"))
        for pick, words in (
            ("ship", ("ship", "wave")),
            ("wave", ("wave", "ship")),
            ("wave", ("salt", "wave")),
            ("salt", ("salt", "lake", "sky")),
        )
    )
    count, score, ties = response_lookup(train, test)
    assert count.tolist() == [2, 2, 1, 0]
    assert score.tolist() == [1, 0, 1, 1 / 3]
    assert ties == 0
    _, score, ties = response_lookup(train, test, exclude_pair=True)
    assert score.tolist() == [0.5, 0.5, 1, 1 / 3]
    assert ties == 2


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
    result = computed["response_lookup"]
    rows = result["slices"]
    assert rows["one"]["turns"] == 263 and rows["one"]["expected_hits"] == 231
    assert result["one_reply_lookup_only"] == 42 and result["one_reply_gpt_only"] == 7
    assert rows["one"]["expected_hits"] - result["one_reply_lookup_only"] == (
        rows["one"]["gpt_hits"] - result["one_reply_gpt_only"]
    )
    assert rows["none"]["expected_hits"] == rows["none"]["embedding_hits"] == 72
    assert sum(r["turns"] for r in rows.values()) == computed["turns"]
    assert sum(r["expected_hits"] for r in rows.values()) == pytest.approx(393 + 1 / 3)
    assert result["minus_gpt_by_group"]["ci"][0] < 0 < result["minus_gpt_by_game"]["ci"][0]
    assert result["held_out_guessers"]["one_available_hits"] == 296
