"""Collect legal claim questions, then check every answer by enumeration."""

import json
from itertools import combinations
from pathlib import Path
from random import Random

from .attention import base
from .game import Game, View
from .rules import VALUE, best
from .strategy import tactical
from .witness import recover


def question(v: View, i: int):
    f = v.flags[i]
    a, b = f.sides[v.player], f.sides[1 - v.player]
    if (
        f.owner != -1
        or f.environment
        or len(a) != 3
        or len(b) not in (1, 2)
        or not all(c in VALUE for c in a + b)
    ):
        return
    pool = v.unseen()
    mine = best(a)
    rank = best(b, pool)
    if rank <= mine:
        return
    example = recover(b, pool, 3, rank)
    candidates = [c for c in example if c in v.hand]
    if len(candidates) != 1:
        return
    c = candidates[0]
    # Choose the same kind of prompt for yes and no. The example always uses the proposed card.
    after = tuple(x for x in pool if x != c)
    remaining = best(b, after)
    yes = remaining <= mine
    alternate = recover(b, after, 3, remaining) if remaining[0] >= 0 else ()
    return dict(
        turn=v.turn,
        seat=v.player,
        flag=i,
        mine=a,
        other=b,
        pool=pool,
        card=c,
        example=example,
        after=alternate,
        yes=yes,
    )


def positions(seed: int):
    p = seed % 2
    g = Game(seed)
    while g.winner is None and not g.stalled and g.turn <= 200:
        v = g.view()
        moves = g.legal()
        if v.player == p and v.phase == "play" and any(m.card in VALUE for m in moves):
            for i in range(9):
                item = question(v, i)
                if item:
                    m = next(m for m in moves if m.card == item["card"])
                    if item["yes"] != (i in {x.target for x in g.project(m).claims()}):
                        raise AssertionError("Replay")
                    yield dict(item, seed=seed, target=m.target)
        g.step((base if v.player == p else tactical)(v, moves))


def check(item):
    a, b = tuple(item["mine"]), tuple(item["other"])
    pool = item["pool"]
    c = item["card"]
    options = list(combinations(pool, 3 - len(b)))

    def rank(pair):
        return best(b + pair)

    top = max(map(rank, options))
    remaining = [pair for pair in options if c not in pair]
    ex = tuple(item["example"])
    alt = tuple(item["after"])
    if not (c in ex and set(ex) <= set(pool) and rank(ex) == top > best(a)):
        raise AssertionError("Bad example")
    if not (c not in alt and set(alt) <= set(pool) and rank(alt) == max(map(rank, remaining))):
        raise AssertionError("Bad alternative")
    if (rank(alt) <= best(a)) != item["yes"]:
        raise AssertionError("Wrong label")


def collect():
    bins = {(n, y): [] for n in (1, 2) for y in (False, True)}
    for seed in range(53000, 54000):
        candidates = list(positions(seed))
        if candidates:

            def bucket(x):
                return bins[len(x["other"]), x["yes"]]

            x = min(candidates, key=lambda x: len(bucket(x)))
            if len(bucket(x)) < 7:
                check(x)
                bucket(x).append(x)
        if all(len(b) == 7 for b in bins.values()):
            break
    else:
        raise ValueError({k: len(b) for k, b in bins.items()})
    items = [x for b in bins.values() for x in b]
    Random(534).shuffle(items)
    return items


if __name__ == "__main__":
    items = collect()
    (Path(__file__).with_name("results") / "probes.json").write_text(
        json.dumps(items, separators=(",", ":")) + "\n"
    )
