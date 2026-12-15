import json

from hanabi.humans import is_critical, reachable
from hanabi.llm import observation
from hanabi.rules import (
    Rules,
    card_name,
    discard,
    hint,
    legal,
    new_game,
    seeded_deck,
    step,
)
from hanabi.solver import copy_state


def example():
    """Replay seed 1 and one hidden-card swap through the real observation and solver."""
    rules = Rules(players=2)
    deck = seeded_deck(rules, 1)
    swapped = deck[:]
    swapped[5], swapped[10] = swapped[10], swapped[5]
    texts, worlds = [], []
    for cards in (deck, swapped):
        state = new_game(rules, cards)
        event = step(state, hint(1, "rank", 2))
        texts.append(observation(state, 1, [event], True))
        card = state.hands[1][0]
        before = reachable(rules, cards, 25, state, budgets=(2000,))
        critical = is_critical(card, state)
        after = copy_state(state)
        assert legal(after, discard(0))
        step(after, discard(0))
        worlds.append(
            {
                "slot_card": card_name(card, rules),
                "critical": critical,
                "before25": before,
                "after25": reachable(rules, cards, 25, after, budgets=(2000,)),
                "after24": reachable(rules, cards, 24, after, budgets=(2000,)),
            }
        )
    return {
        "seed": 1,
        "swapped_deck_positions_zero_based": [5, 10],
        "hint_rank": 2,
        "slot_one_based": 1,
        "same_observation": texts[0] == texts[1],
        "worlds": worlds,
    }


if __name__ == "__main__":
    print(json.dumps(example(), indent=2))
