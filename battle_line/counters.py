"""One-reply analysis using only the acting player's information."""

from dataclasses import dataclass
from functools import lru_cache
from math import comb

from .game import Game, Move, View
from .rules import TACTICS, VALUE, best, won
from .strategy import Forecast


@dataclass(frozen=True)
class Pool:
    known: frozenset[str]
    unknown: frozenset[str]
    slots: int

    def chance(self, answers: set[str]) -> float:
        """Probability of at least one answer in a uniform hand of this type."""
        if answers & self.known:
            return 1.0
        n = len(self.unknown)
        return 1 - comb(n - len(answers & self.unknown), self.slots) / comb(n, self.slots)


def pool(v: View, tactics: bool) -> Pool:
    cards = set(TACTICS if v.tactics else ()) if tactics else set(VALUE)
    cards.difference_update(v.discards, v.hand, v.tops[int(tactics)])
    for f in v.flags:
        cards.difference_update(f.cards())
    known = cards.intersection(v.known)
    hidden = cards - known
    slots = len(hidden) - v.counts[int(tactics)] + len(v.tops[int(tactics)])
    if not 0 <= slots <= len(hidden):
        raise ValueError("Impossible hidden card count")
    return Pool(frozenset(known), frozenset(hidden), slots)


def counters(g: Game, forecast: Forecast, possible: Pool):
    """Which individual Tactics can invalidate each public proof before next turn?

    Opponent takes available claims first. Troop plays can only narrow
    the set of completions, so an existing proof survives all of them.
    """
    p = g.player
    q = 1 - p
    targets = set(forecast.claims)

    def victory(claims: set[int]) -> bool:
        return won(tuple(p if i in claims else f.owner for i, f in enumerate(g.flags)), p)

    threat = not forecast.danger and victory(targets)
    blocked = {i: set() for i in targets}
    stops: set[str] = set()
    if (
        targets
        and not forecast.danger
        and g.played[q] <= g.played[p]
        and (possible.known or possible.slots)
    ):
        # g is a disposable projection. Use only public placements and a
        # union of possible *single* cards, never the true opposing hand.
        h = Game.public_position(g.view())
        h.turn = max(h.placed.values(), default=0) + 1
        h.player = q
        h.phase = "claim"
        for i in forecast.replies:
            h._apply(Move("claim", i))
        h.phase = "play"
        h.hands[q] = sorted(possible.known | (possible.unknown if possible.slots else frozenset()))
        for m in h.plays():
            if m.target not in targets and m.source not in targets:
                continue
            child = h.project(m)
            child.player = p
            remain = {c.target for c in child.claims()}
            for i in targets - remain:
                blocked[i].add(m.card)
            if threat and not victory(remain):
                stops.add(m.card)
    return dict(
        threat=threat,
        stop=possible.chance(stops),
        stoppers=sorted(stops),
        risks=[
            dict(flag=i, cards=sorted(blocked[i]), chance=possible.chance(blocked[i]))
            for i in sorted(targets)
        ],
    )


@lru_cache(maxsize=1024)
def last_slot(theirs: tuple[str, ...], size: int, fog: bool, troops: Pool):
    """Group one-card Troop replies by final rank, preserving known cards."""
    if len(theirs) != size - 1:
        return ()
    ranks = {}
    for c in sorted(troops.unknown | troops.known):
        rank = best((*theirs, c), (), size, fog)
        ranks.setdefault(rank, set()).add(c)
    stronger = set()
    distribution = []
    for rank in sorted(ranks, reverse=True):
        stronger.update(ranks[rank])
        distribution.append((*rank, troops.chance(stronger)))
    return tuple(distribution)
