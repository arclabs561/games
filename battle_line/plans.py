"""Deduplicate projected sides. Only the observer's cards and public facts enter here."""

from dataclasses import asdict
from itertools import combinations

from .game import Flag, Game, Move, View
from .rules import LEADERS, VALUE, WILD, best
from .strategy import forecast_play


def plans(v: View, moves: tuple[Move, ...]):
    root = Game.public_position(v)
    p = v.player
    troops = tuple(c for c in v.unseen() if c not in v.hand and c not in v.tops[0])
    table = []
    ids: dict[Flag, int] = {}

    def identify(f: Flag) -> int:
        if f in ids:
            return ids[f]
        ours, theirs = f.sides[p], f.sides[1 - p]
        # Troops from hand cannot also be in the opposing hand. A moved
        # face-up card (Traitor or Redeploy) was already outside the pool.
        ceiling = best(theirs, troops, f.size, f.fog)
        finishes = []
        if ours and f.owner == -1:
            for ix in combinations(range(len(v.hand)), f.size - len(ours)):
                add = tuple(v.hand[i] for i in ix)
                if any(c not in VALUE and c not in WILD for c in add):
                    continue
                rank = best(ours + add, (), f.size, f.fog)
                mask = sum(1 << i for i in ix)
                leaders = sum(c in LEADERS for c in add)
                tactics = sum(c in WILD for c in add)
                finishes.append((mask, *rank, tactics, leaders))
        ids[f] = len(table)
        table.append(
            dict(
                ours=ours, theirs=theirs, size=f.size, fog=f.fog, ceiling=ceiling, finishes=finishes
            )
        )
        return ids[f]

    options = []
    for m in moves:
        h, prediction = forecast_play(root, m)
        spent = 1 << v.hand.index(m.card) if m.card in v.hand else 0
        options.append(
            dict(
                **asdict(prediction),
                line=[identify(f) for f in h.flags],
                spent=spent,
                leader=h.leaders[p],
                allowance=1 + h.played[1 - p] - h.played[p],
            )
        )
    return dict(table=table, options=options)
