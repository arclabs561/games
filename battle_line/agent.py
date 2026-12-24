"""Policies see a snapshot, never the simulator or its random generator."""

from collections.abc import Callable
from functools import cache
from random import Random

from .game import Move, View
from .rules import ENV, VALUE, WILD, best, won

type Policy = Callable[[View, tuple[Move, ...]], Move]


def baseline(seed: int) -> Policy:
    """Uniform legal play, always claiming and avoiding voluntary passes."""
    rng = Random(seed)

    def choose(view: View, moves: tuple[Move, ...]) -> Move:
        return rng.choice([m for m in moves if m.card not in ("pass", "done")] or moves)

    return choose


def greedy(v: View, moves: tuple[Move, ...]) -> Move:
    """Prefer formations we can finish from hand and flags on a winning line."""
    if len(moves) == 1:
        return moves[0]
    p = v.player
    if v.phase == "claim":
        return moves[0]
    if v.phase in ("draw", "scout"):
        want = (
            "tactic"
            if v.played[p] <= v.played[1 - p] and all(c in VALUE for c in v.hand)
            else "troop"
        )
        return next(m for m in moves if m.card == want)
    if v.phase == "return":
        return min(moves, key=lambda m: VALUE.get(m.card, 11))
    owners = tuple(f.owner for f in v.flags)

    @cache
    def weight(i: int) -> float:
        def wins(q: int) -> bool:
            return won((*owners[:i], q, *owners[i + 1 :]), q)

        return 30 * wins(p) + 20 * wins(1 - p) + 4 - abs(i - 4)

    @cache
    def strength(side: tuple[str, ...], size: int, fog: bool) -> float:
        pool = [c for c in v.hand if c in VALUE and c not in side]
        rank, total = best(side, pool, size, fog)
        if rank < 0:
            return sum(VALUE.get(c, 8) for c in side)
        return 12 * rank + total

    unseen = v.unseen()

    @cache
    def ceiling(i: int):
        f = v.flags[i]
        return best(f.sides[1 - p], unseen, f.size, f.fog)

    def score(m: Move) -> float:
        c = m.card
        if c == "pass":
            return -100
        if c == "Scout":
            return 23
        if c == "Redeploy" and (m.target < 0 or m.subject in ENV):
            return -10
        if c == "Deserter":
            other = v.flags[m.source].sides[1 - p]
            return 10 * len(other) + VALUE.get(m.subject, 10) + weight(m.source)
        f = v.flags[m.target]
        own, other = f.sides[p], f.sides[1 - p]
        importance = weight(m.target)
        if c == "Mud":
            return 30 if len(other) == 3 and len(own) < 3 else -5
        if c == "Fog":
            return sum(VALUE.get(x, 8) for x in own) - sum(VALUE.get(x, 8) for x in other)
        card = m.subject if m.subject else c
        side = own + (card,)
        value = strength(side, f.size, f.fog) + importance + 5 * len(own)
        if c == "Redeploy":
            value -= 20 + weight(m.source)
        if c == "Traitor":
            value += 12 + weight(m.source)
        if len(side) == f.size and not (c == "Traitor" and m.source == m.target):
            rank = best(side, (), f.size, f.fog)
            if len(other) == f.size and rank <= ceiling(m.target):
                return -50
            # A newly visible Troop can itself rule out the best reply.
            bound = ceiling(m.target)
            if rank < bound and c in VALUE and len(other) < f.size:
                bound = best(other, (t for t in unseen if t != c), f.size, f.fog)
            if rank >= bound:
                if not v.advanced and won((*owners[: m.target], p, *owners[m.target + 1 :]), p):
                    return 1000
                value += 50 + 3 * importance
        if c in WILD and len(side) < f.size:
            value -= 15
        return value

    return max(moves, key=score)
