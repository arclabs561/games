"""Three-player witnesses for ending, infinite play, and escape from a two-player trap.

Run ``python -m egyptian_ratscrew.bystander`` to reproduce the finite traces.
A repeated full state certifies the infinite continuation of the balanced deal.
"""

import json
from collections import Counter
from fractions import Fraction
from itertools import combinations
from math import factorial, prod
from pathlib import Path

from egyptian_ratscrew.termination import State, _next_card, ended, moves, start
from egyptian_ratscrew.traps import NEVER_ENDS, components
from tenzi.optimal import solve_linear

HANDS = (*NEVER_ENDS, ())
FINISH = (2, 0)
BALANCED = ((2, 2, "J"), ("J", 6, 4), (5, 3, 7))
RESULTS = Path(__file__).with_suffix(".json")


def trace(winners: tuple[int, ...], hands=HANDS) -> dict:
    """Lay cards until the game ends or its full state repeats after the chosen slaps."""
    state = start(hands)
    seen = {}
    cards = []
    decisions = []
    used = 0
    while not ended(state) and (state, used) not in seen:
        seen[state, used] = len(cards)
        cards.append(_next_card(state))
        options = moves(state)
        if len(options) > 1:
            if used == len(winners):
                raise ValueError("the trace needs another slap winner")
            winner = winners[used]
            used += 1
            decisions.append({"card": len(cards), "winner": winner + 1})
            state = dict(options)[winner]
        else:
            state = options[0][1]
    if used != len(winners):
        raise ValueError("the trace did not use all slap winners")
    loop_at = None if ended(state) else seen[state, used]
    return {
        "decisions": decisions,
        "cards": cards,
        "winner": next((i + 1 for i, h in enumerate(state.hands) if h), None)
        if ended(state)
        else None,
        "loop_at": loop_at,
        "loop_length": len(cards) - loop_at if loop_at is not None else 0,
        "fair_probability": str(Fraction(1, 3 ** len(winners))),
    }


def normalize(state: State) -> State:
    """After a collection, put the leader first and rename the five singleton ranks."""
    if state.pile or state.challenger is not None or state.owed:
        raise ValueError("rotate only between tricks")
    hands = state.hands[state.player :] + state.hands[: state.player]
    names = iter(range(3, 8))
    return start([tuple(c if c in (2, "J") else next(names) for c in hand) for hand in hands])


def patterns():
    """Choose the two jacks and two twos. Each pattern stands for 5! rank orders."""
    for jacks in combinations(range(9), 2):
        for twos in combinations([i for i in range(9) if i not in jacks], 2):
            names = iter(range(3, 8))
            cards = ["J" if i in jacks else 2 if i in twos else next(names) for i in range(9)]
            yield normalize(start([cards[i::3] for i in range(3)]))


def next_slap(state: State, *, require_all: bool = False) -> list[State] | int:
    """Return all three successors, or 0 for a finish and 1 for a slap-free loop."""
    seen = set()
    while not ended(state) or (require_all and state.pile):
        if state in seen:
            return 1
        seen.add(state)
        options = moves(state)
        if len(options) > 1:
            return [normalize(t) for _, t in options]
        state = options[0][1]
    return 0


def fair_shuffle(*, require_all: bool = False) -> dict:
    """Solve the chance of infinite play for every even deal of this particular deck."""
    states = list(patterns())
    count = len(states)
    index = {s: i for i, s in enumerate(states)}
    values: dict[int, Fraction] = {}
    edges: list[list[tuple[int | None, int]]] = []
    for i, state in enumerate(states):  # newly reached states join the same queue
        result = next_slap(state, require_all=require_all)
        edges.append([])
        if isinstance(result, int):
            values[i] = Fraction(result)
            continue
        for seat, child in enumerate(result):
            if child not in index:
                index[child] = len(states)
                states.append(child)
            edges[i].append((seat, index[child]))

    # Tarjan returns components in reverse dependency order. A closed component
    # with slaps would itself be a trap, so check for one before solving.
    groups = components([i for i in range(len(states)) if i not in values], edges)
    for group in groups:
        cols = {i: j for j, i in enumerate(group)}
        if not any(t in values for i in group for _, t in edges[i]):
            raise ValueError("found a closed class with continuing slaps")
        rows = []
        for i in group:
            row = [Fraction(0)] * (len(group) + 1)
            row[cols[i]] = Fraction(3)
            for _, t in edges[i]:
                if t in cols:
                    row[cols[t]] -= 1
                else:
                    row[-1] += values[t]
            rows.append(row)
        values.update(zip(group, solve_linear(rows), strict=True))

    first = edges[index[normalize(start(BALANCED))]]
    initial = [values[i] for i in range(count)]
    return {
        "patterns": count,
        "states": len(states),
        "largest_system": max(map(len, groups)),
        "certain_loop": initial.count(Fraction(1)),
        "certain_end": initial.count(Fraction(0)),
        "mixed": sum(0 < p < 1 for p in initial),
        "infinite": str(sum(initial) / count),
        "given_first_winner": [str(values[i]) for _, i in first],
        "displayed": str(values[index[normalize(start(BALANCED))]]),
    }


def findings() -> dict:
    counts = Counter(card for hand in BALANCED for card in hand)
    deal_probability = Fraction(prod(factorial(n) for n in counts.values()), factorial(9))
    return {
        "hands": HANDS,
        "finish": trace(FINISH),
        "fair_shuffle": fair_shuffle(),
        "collect_all": fair_shuffle(require_all=True),
        "balanced": {
            "hands": BALANCED,
            "deal_probability": str(deal_probability),
            "shuffle_loop_bound": str(deal_probability / 3),
            "finish": trace((1, 1), BALANCED),
            "loop": trace((2,), BALANCED),
        },
    }


if __name__ == "__main__":
    RESULTS.write_text(json.dumps(findings(), indent=2) + "\n")
