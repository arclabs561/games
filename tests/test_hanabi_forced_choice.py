"""Reachability and indistinguishability of a standard-deck final decision."""

import copy
import json
import subprocess
import sys

import pytest

from hanabi.forced_choice import WITNESS, check, check_family, check_rescue
from hanabi.humans import reachable
from hanabi.llm import possible_values
from hanabi.rules import Action, Rules, hint, legal_actions, new_game, seeded_deck, step
from hanabi.solver import brute_winnable, copy_state


def test_same_entire_history_disjoint_winning_moves():
    document = json.loads(WITNESS.read_text())
    assert document["deck"] == seeded_deck(Rules(), 5)
    result = check(document)
    assert result["prefix_turns"] == 59
    assert result["identical_decision_observations"] == 30
    assert result["board"] == [5, 5, 5, 4, 5]
    assert result["hints"] == 8 and result["lives"] == 3
    for world, winning in zip(result["worlds"], ("PLAY 5", "PLAY 4"), strict=True):
        assert world["winning_actions"] == [winning]
        assert len(world["final_scores"]) == 12
        assert world["final_scores"][winning] == 25
        assert {v for a, v in world["final_scores"].items() if a != winning} == {24}


def test_physical_cards_stay_hidden_and_every_final_branch_is_decided():
    """Track deck positions without the checker or its observation formatter.

    The five permuted physical cards must enter player 1's hand and never leave.
    The unbounded brute-force solver checks every final action's exact ceiling.
    """
    document = json.loads(WITNESS.read_text())
    rules = Rules()
    for swapped in (False, True):
        deck = document["deck"][:]
        if swapped:
            deck[44], deck[49] = deck[49], deck[44]
        state = new_game(rules, deck)
        positions = [list(range(5)), list(range(5, 10))]
        colors = ("RED", "YELLOW", "GREEN", "BLUE", "WHITE")
        for turn, text in enumerate(document["actions"]):
            if turn == 57:
                assert (state.score, state.deck_left, state.hints) == (23, 1, 7)
                assert hint(0, "rank", 5) in legal_actions(state)
                assert any(a.kind == "discard" for a in legal_actions(state))
                full = copy_state(state)
                full.hints = 8
                assert all(a.kind != "discard" for a in legal_actions(full))
            words = text.split()
            if words[0] == "HINT":
                value = words[2]
                action = hint(
                    int(words[1]),
                    "rank" if value.isdigit() else "color",
                    int(value) if value.isdigit() else colors.index(value),
                )
            else:
                index = int(words[1]) - 1
                action = Action(words[0].lower(), index)
                removed = positions[state.current].pop(index)
                assert removed not in (36, 38, 42, 44, 49)
                if state.deck_left:
                    if state.pos in (36, 38, 42, 44, 49):
                        assert state.current == 1
                    positions[state.current].append(state.pos)
            step(state, action)
        assert positions[1] == [36, 38, 42, 44, 49]
        assert state.turns_left == 1 and state.score == 24
        assert possible_values(state, 1) == [[0, 5, 11, 19, 20]] * 5
        winners = []
        for action in legal_actions(state):
            after = copy_state(state)
            step(after, action)
            assert after.over
            assert brute_winnable(rules, deck, target=24, start=after)
            if brute_winnable(rules, deck, target=25, start=after):
                winners.append(action)
        assert winners == [Action("play", 3 if swapped else 4)]


def test_all_five_slots_are_possible_after_the_same_history():
    document = json.loads(WITNESS.read_text())
    result = check_family(document)
    assert result["prefix_turns"] == 59
    assert result["identical_decision_observations"] == 30
    assert result["orderings"] == 120
    assert result["winning_action_counts"] == {f"PLAY {i}": 24 for i in range(1, 6)}
    assert result["final_scores"] == [24, 25]


def test_family_rejects_a_permutation_of_visible_cards():
    document = json.loads(WITNESS.read_text())
    document["hidden_positions_zero_based"][-1] = 43
    with pytest.raises(ValueError, match="visible hand"):
        check_family(document)


def test_delaying_the_final_draw_rescues_every_ordering():
    document = json.loads(WITNESS.read_text())
    result = check_rescue(document)
    assert result["orderings"] == 120
    assert result["branches"] == {"blue_five_drawn_last": 24, "blue_five_already_held": 96}
    assert result["common_prefix_turns"] == 57
    assert result["final_turns"] == [61]
    assert result["score"] == 25
    document["actions"] = document["actions"][:56]
    with pytest.raises(ValueError, match="rescue must start"):
        check_rescue(document)


def test_waiting_until_after_the_last_draw_leaves_no_time_for_a_hint():
    from hanabi.llm import parse_action

    document = json.loads(WITNESS.read_text())
    state = new_game(Rules(), document["deck"])
    for text in document["actions"][:58]:
        action = parse_action(text, state)
        assert action is not None
        step(state, action)
    assert state.score == 23 and state.turns_left == 2
    hints = [a for a in legal_actions(state) if a.kind == "hint"]
    assert hints
    for action in hints:
        after = copy_state(state)
        step(after, action)
        assert after.score == 23 and after.turns_left == 1
        for final in legal_actions(after):
            end = copy_state(after)
            step(end, final)
            assert end.over and end.score <= 24


@pytest.mark.parametrize("corruption", ["visible", "prefix", "deck", "same"])
def test_reject_corrupt_witness(corruption):
    document = copy.deepcopy(json.loads(WITNESS.read_text()))
    if corruption == "visible":
        document["swap_positions_zero_based"] = [43, 49]
    elif corruption == "prefix":
        document["actions"].pop()
    elif corruption == "deck":
        document["deck"][0] = document["deck"][0] + 1
    else:
        document["swap_positions_zero_based"] = [44, 44]
    with pytest.raises(ValueError):
        check(document)


def test_checker_rejects_with_assertions_disabled():
    subprocess.run(
        [
            sys.executable,
            "-O",
            "-c",
            "import json\n"
            "from hanabi.forced_choice import WITNESS, check\n"
            "document = json.loads(WITNESS.read_text())\n"
            "document['actions'].pop()\n"
            "try: check(document)\n"
            "except ValueError: pass\n"
            "else: raise RuntimeError('accepted corrupt witness')\n",
        ],
        check=True,
    )


def test_earlier_discard_example_has_a_common_safe_hint():
    rules = Rules()
    for swapped in (False, True):
        deck = seeded_deck(rules, 1)
        if swapped:
            deck[5], deck[10] = deck[10], deck[5]
        state = new_game(rules, deck)
        step(state, hint(1, "rank", 2))
        step(state, hint(0, "color", 0))
        assert reachable(rules, deck, 25, state, budgets=(2000,)) is True
