"""Compare joint deductions with the hands a tiny deck can actually supply."""

import json
import os
from itertools import permutations, product
from pathlib import Path

import pytest

from hanabi.deductions import OUT, new_plays, safe_slots, singles, survey
from hanabi.llm import possible_values
from hanabi.rules import Rules, color_of, full_deck, new_game, rank_of


def test_two_unknown_twos_make_the_third_card_safe():
    rules = Rules(colors=2, counts=(2, 1), hand_size=3, players=1)
    state = new_game(rules, [1, 3, 0, 0, 2, 2])
    state.knowledge[0] = [(3, 2), (3, 2), (3, 3)]
    assert singles(state, 0) == [[1, 3], [1, 3], [0, 1, 2, 3]]
    assert new_plays(state) == (True, [2])
    assert safe_slots(state, singles(state, 0)) == set()
    assert safe_slots(state, possible_values(state, 0)) == {2}
    state.knowledge[0][0] = (1, 2)
    assert singles(state, 0) == [[1], [3], [0, 2]]
    assert new_plays(state) == (False, [])


def test_all_feasible_hints_against_physical_copies():
    rules = Rules(colors=2, counts=(2, 1), hand_size=3, players=1)
    state = new_game(rules, full_deck(rules))
    hands = set(permutations(full_deck(rules), 3))

    def fits(card, masks):
        colors, ranks = masks
        return colors & (1 << color_of(card, rules)) and ranks & (1 << (rank_of(card, rules) - 1))

    for hints in product(product(range(1, 4), repeat=2), repeat=3):
        possible = [hand for hand in hands if all(fits(hand[i], hints[i]) for i in range(3))]
        if possible:
            state.knowledge[0] = [(colors, ranks) for colors, ranks in hints]
            expected = [sorted({hand[i] for hand in possible}) for i in range(3)]
            assert possible_values(state, 0) == expected


def test_new_safe_slot_need_not_be_the_first_safe_option():
    rules = Rules(colors=2, counts=(2, 1), hand_size=4, players=1)
    state = new_game(rules, [1, 3, 0, 2, 0, 2])
    state.knowledge[0] = [(3, 2), (3, 2), (3, 3), (2, 1)]
    assert new_plays(state) == (True, [2])
    assert safe_slots(state, singles(state, 0)) == {3}
    assert safe_slots(state, possible_values(state, 0)) == {2, 3}


@pytest.mark.skipif("AH2AC2" not in os.environ, reason="needs the four AH2AC2 files")
def test_all_recorded_turns():
    assert survey(Path(os.environ["AH2AC2"])) == json.loads((OUT / "deductions.json").read_text())
