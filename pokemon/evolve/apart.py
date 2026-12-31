"""What a program does more or less often than good ones do in the same recorded positions.

A habit that costs a little each time does not show when choices are measured one by one, as the copies of a battle go on with the same habit. It does show beside others.
In 12 programs from which a part worth some points had been taken, an edit won back 1.6 ± 0.55 points more with this in the question, and nothing without it.
"""

import json
from pathlib import Path

import numpy as np

from pokemon.evolve import blame

# With how many programs one is compared, in how many positions a fact has to be a matter of choice, how many points outside their range are told, and how many lines at most.
GOOD, ENOUGH, FAR, LINES = 8, 30, 3, 6
SWITCH, HARDEST = "a switch by its own will", "the attack that does most"
# What says nothing about the action itself, and what a field holds if there is nothing to say.
OTHER, NOTHING = {"kind", "uses", "works", "against"}, ("none", {})


def facts(action: dict, hardest: float) -> set[str]:
    if action["kind"] == "switch":
        return {SWITCH}
    said = blame.marks({k: v for k, v in action.items() if k not in OTHER and v not in NOTHING})
    most = {HARDEST} if action.get("attack") and action["damage"] == hardest else set()
    return {f"a move with {x}" for x in said if not x.startswith("type")} | most


def good(me: int, does: dict[int, list | None], ratings: dict[int, float]) -> list[list] | None:
    """What the best rated others choose, without copies of this one or of each other, or None if there are too few."""
    found: list[list] = []
    mine = does.get(me)
    for i in sorted(ratings, key=lambda i: -ratings[i]):
        if does.get(i) is not None and does[i] != mine and does[i] not in found:
            found.append(does[i])  # ty: ignore[invalid-argument-type]
        if len(found) == GOOD:
            return found
    return None


class Habits:
    def __init__(self, positions: Path):
        states = [s for battle in json.loads(positions.read_text()) for s in battle]
        self.facts: dict[int, list[set[str]]] = {}
        for k, s in enumerate(states):
            if not s["forced"]:
                hardest = max((a["damage"] for a in s["actions"] if a.get("attack")), default=0)
                self.facts[k] = [facts(a, hardest) for a in s["actions"]]
        # Where each fact was a matter of choice. What all moves have only repeats how often a program switches.
        self.where: dict[str, list[int]] = {}
        for x in sorted({x for some in self.facts.values() for a in some for x in a}):
            where = [k for k, some in self.facts.items() if len({x in a for a in some}) == 2]
            same = x != SWITCH and all((x in a) != (SWITCH in a) for k in where for a in self.facts[k])  # fmt: skip
            if len(where) >= ENOUGH and not same:
                self.where[x] = where

    def shares(self, choices: list[int]) -> dict[str, float]:
        """In how many percent of the positions where it could, a program took an action with each fact."""
        return {x: 100 * float(np.mean([x in self.facts[k][choices[k]] for k in where])) for x, where in self.where.items()}  # fmt: skip

    def told(self, mine: list[int], others: list[list[int]]) -> str:
        """The part of a question that says so, for the choices of one program and of good ones."""
        its, theirs = self.shares(mine), [self.shares(x) for x in others]
        rows = []
        for x, share in its.items():
            low, high = min(o[x] for o in theirs), max(o[x] for o in theirs)
            if (far := max(low - share, share - high)) >= FAR:
                rows.append((far, f"- {x}: {share:.0f}% ({low:.0f} to {high:.0f}, {len(self.where[x])} positions)"))  # fmt: skip
        lines = [row for _, row in sorted(rows, reverse=True)[:LINES]]
        return "\n\n".join(
            [
                "# Its habits beside those of good programs",
                f"It and {len(others)} good programs were given the same {len(self.facts)} recorded positions. For each fact of an action: in what share of the positions where it could take an action with that fact or one without, it took one with it. In brackets the lowest and the highest share of the {len(others)}. Only facts where it is outside their range are shown, farthest first.",
                "A habit that costs a little each time does not show in single choices, as above. To be different is not to be wrong, but find out which lines of the program cause it.",
                "\n".join(lines)
                or f"In none of {len(self.where)} facts is it outside their range.",
            ]
        )
