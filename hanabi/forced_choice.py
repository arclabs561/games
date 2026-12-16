"""A legal last turn in which the needed card can occupy any of five slots.

The saved prefix was found on standard two-player seed 5 with the open solver.
Checking it needs no search. Each possible final action ends the game, so its
score is its exact ceiling. Player 1 sees the same history in both worlds.
"""

from __future__ import annotations

import json
from collections import Counter
from itertools import permutations
from pathlib import Path

from hanabi.llm import move_text, observation, parse_action, possible_values
from hanabi.rules import (
    Action,
    Rules,
    card_name,
    color_of,
    full_deck,
    hint,
    legal_actions,
    new_game,
    rank_of,
    step,
)
from hanabi.solver import copy_state

WITNESS = Path(__file__).with_name("results") / "forced-choice.json"


def _check_decks(document: dict, decks: list[list[int]]) -> dict:
    """Replay all decks, rejecting any difference in the player's information.

    The document supplies the observing player and the common action prefix.
    It contains no claimed score or solver verdict for the checker to trust.
    The observation formatter lists the current player's legal actions, so
    compare its full text only when the observing player is about to act.
    Public events and the visible hand are compared after every action.
    """
    rules = Rules(players=2)
    if any(Counter(deck) != Counter(full_deck(rules)) for deck in decks):
        raise ValueError("The witness must use the standard deck.")
    player = document["observing_player"]
    if player not in (0, 1):
        raise ValueError("The observing player must be 0 or 1.")
    states = [new_game(rules, cards) for cards in decks]
    events = [[] for _ in decks]
    observations = 0

    def same_information():
        nonlocal observations
        left = states[0]
        for right, history in zip(states[1:], events[1:], strict=True):
            if events[0] != history or left.hands[1 - player] != right.hands[1 - player]:
                raise ValueError("The player can distinguish the public history or visible hand.")
            if left.knowledge[player] != right.knowledge[player]:
                raise ValueError("The hints distinguish the player's hands.")
        if left.current == player:
            views = [
                observation(state, player, history, deduction=True, last=len(history))
                for state, history in zip(states, events, strict=True)
            ]
            if any(view != views[0] for view in views[1:]):
                raise ValueError("The player's decision observations differ.")
            observations += 1

    same_information()
    for text in document["actions"]:
        for state, history in zip(states, events, strict=True):
            action = parse_action(text, state)
            if action is None:
                raise ValueError(f"Illegal witness action on turn {state.turn}: {text}")
            history.append(step(state, action))
        same_information()

    worlds = []
    for state in states:
        if state.over or state.current != player or state.turns_left != 1 or state.score != 24:
            raise ValueError("The prefix must reach the observer's last turn with score 24.")
        scores = {}
        for action in legal_actions(state):
            after = copy_state(state)
            step(after, action)
            if not after.over:
                raise ValueError("A final action did not end the game.")
            scores[move_text(action, rules)] = after.score
        winning = [action for action, score in scores.items() if score == rules.max_score]
        if not winning:
            raise ValueError("Each world must permit a perfect score.")
        worlds.append(
            {
                "hand": [card_name(c, rules) for c in state.hands[player]],
                "winning_actions": winning,
                "final_scores": scores,
            }
        )
    if set(worlds[0]["winning_actions"]).intersection(
        *(world["winning_actions"] for world in worlds[1:])
    ):
        raise ValueError("The worlds still share a winning action.")
    return {
        "prefix_turns": len(document["actions"]),
        "identical_decision_observations": observations,
        "player": player,
        "board": states[0].board,
        "hints": states[0].hints,
        "lives": states[0].lives,
        "worlds": worlds,
    }


def check(document: dict) -> dict:
    """Check the two-world illustration, including all their final actions."""
    deck = document["deck"]
    i, j = document["swap_positions_zero_based"]
    if not (0 <= i < len(deck) and 0 <= j < len(deck)) or deck[i] == deck[j]:
        raise ValueError("The swap must exchange two different cards in the deck.")
    swapped = list(deck)
    swapped[i], swapped[j] = swapped[j], swapped[i]
    return _check_decks(document, [deck, swapped])


def check_family(document: dict) -> dict:
    """Check all 120 permutations and count which final slot wins in each.

    The hidden positions are a certificate to check, not assumed hidden.
    Moving a card into the visible hand or changing a past hint is rejected
    during replay. Every final action is evaluated in each possible world.
    """
    original = document["deck"]
    positions = document["hidden_positions_zero_based"]
    if len(positions) != 5 or len(set(positions)) != 5:
        raise ValueError("The family must permute five different deck positions.")
    if any(not 0 <= i < len(original) for i in positions):
        raise ValueError("A hidden position is outside the deck.")
    cards = [original[i] for i in positions]
    if len(set(cards)) != 5:
        raise ValueError("The five cards must be distinct.")
    decks = []
    for order in permutations(cards):
        deck = original[:]
        for i, card in zip(positions, order, strict=True):
            deck[i] = card
        decks.append(deck)
    result = _check_decks(document, decks)
    worlds = result.pop("worlds")
    winners = Counter()
    for world in worlds:
        if len(world["winning_actions"]) != 1:
            raise ValueError("Each ordering must have exactly one winning move.")
        winners.update(world["winning_actions"])
    return result | {
        "orderings": len(worlds),
        "winning_action_counts": dict(sorted(winners.items())),
        "final_scores": sorted({v for world in worlds for v in world["final_scores"].values()}),
    }


def check_rescue(document: dict) -> dict:
    """Delay the final draw and finish all 120 worlds using only each player's view."""
    rules = Rules(players=2)
    positions = document["hidden_positions_zero_based"]
    original = document["deck"]
    choices = {}
    branches = Counter()
    endings = []
    for cards in permutations(original[i] for i in positions):
        deck = original[:]
        for i, card in zip(positions, cards, strict=True):
            deck[i] = card
        state = new_game(rules, deck)
        history = []
        for text in document["actions"][:57]:
            action = parse_action(text, state)
            if action is None:
                raise ValueError("The rescue prefix is illegal.")
            history.append(step(state, action))
        if state.score != 23 or state.deck_left != 1 or state.current != 1:
            raise ValueError("The rescue must start before the last draw at score 23.")

        def play_known_five(state=state):
            candidates = possible_values(state, state.current)
            slots = [
                i
                for i, values in enumerate(candidates)
                if values
                and all(
                    rank_of(c, rules) == 5 and state.board[color_of(c, rules)] == 4 for c in values
                )
            ]
            if len(slots) != 1:
                raise ValueError("The player cannot identify one safely playable five.")
            return Action("play", slots[0])

        def act(action, state=state, history=history):
            view = observation(state, state.current, history, deduction=True, last=len(history))
            if view in choices and choices[view] != action:
                raise ValueError("The rescue chooses differently with the same information.")
            choices[view] = action
            if action not in legal_actions(state):
                raise ValueError("The rescue action is illegal.")
            history.append(step(state, action))

        act(hint(0, "rank", 5))
        # Player 0 can see whether player 1 already holds a five. The only
        # such card in this family is B5. No access to their own hand is used.
        if any(rank_of(c, rules) == 5 for c in state.hands[1]):
            branches["blue_five_already_held"] += 1
            act(hint(1, "rank", 5))
            act(play_known_five())
            act(play_known_five())
        else:
            branches["blue_five_drawn_last"] += 1
            act(play_known_five())
            act(hint(0, "rank", 5))
            act(play_known_five())
        if not state.over or state.score != 25:
            raise ValueError("The rescue did not finish with a perfect score.")
        endings.append(state.turn)
    return {
        "common_prefix_turns": 57,
        "orderings": len(endings),
        "branches": dict(branches),
        "final_turns": sorted(set(endings)),
        "score": 25,
    }


if __name__ == "__main__":
    witness = json.loads(WITNESS.read_text())
    print(
        json.dumps(
            {
                "pair": check(witness),
                "family": check_family(witness),
                "rescue": check_rescue(witness),
            },
            indent=2,
        )
    )
