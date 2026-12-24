"""Test one card at a time. Keep the flags it proves only until changing cards."""

import json
from collections import Counter
from itertools import groupby
from pathlib import Path

from .agent import greedy
from .attention import base, grouped, scan
from .game import Game, Move, View
from .rules import VALUE, best, won
from .sim import play
from .strategy import tactical


def first_win(v: View, troops: tuple[Move, ...], stats: Counter[str], *, prepare=None):
    """Standard rules. Assumes the engine's card-major legal order."""
    if v.advanced or v.phase != "play":
        raise ValueError("Expected standard play")
    p = v.player
    full = {i for i, f in enumerate(v.flags) if f.owner < 0 and len(f.sides[p]) == f.size}
    ready = {i for i, f in enumerate(v.flags) if f.owner < 0 and len(f.sides[p]) == f.size - 1}

    def enough(flags):
        return won(tuple(p if i in flags else f.owner for i, f in enumerate(v.flags)), p)

    anywhere = enough(full)
    viable = {i for i in ready if enough(full | {i})}
    if not anywhere and not viable:
        stats["skipped"] += 1
        return None
    if prepare is None:
        fixed = {m.target for m in Game.public_position(v).claims()}
        needed = {}
    else:
        fixed, needed = prepare(v, full, stats)
    stats["current"] += len(full)
    unseen = v.unseen()
    for c, choices in groupby(troops, key=lambda m: m.card):
        pool = tuple(x for x in unseen if x != c)
        proved = fixed.copy()
        for i in full - fixed:
            f = v.flags[i]
            if len(f.sides[1 - p]) == f.size:
                continue
            if i in needed and c not in needed[i]:
                continue
            stats["remote"] += 1
            if best(f.sides[p], (), f.size, f.fog) >= best(f.sides[1 - p], pool, f.size, f.fog):
                proved.add(i)
        if enough(proved):
            return next(choices)
        for m in choices:
            if m.target not in viable or not enough(proved | {m.target}):
                continue
            f = v.flags[m.target]
            stats["local"] += 1
            mine = best(f.sides[p] + (c,), (), f.size, f.fog)
            theirs = best(f.sides[1 - p], pool, f.size, f.fog)
            if mine > theirs or (mine == theirs and len(f.sides[1 - p]) < f.size):
                return m
    return None


def sweep(v: View, moves: tuple[Move, ...]):
    """Use short unchanged for advanced play, claims, draws and passing."""
    troops = tuple(m for m in moves if m.card in VALUE) if v.phase == "play" else ()
    if not troops or v.advanced:
        return base(v, moves)
    stats = Counter()
    return first_win(v, troops, stats) or grouped(v, troops, stats)


def audit(strong: bool, n: int):
    """Replay the short trajectories, checking equality with the exhaustive search."""
    stats = Counter()
    examples = []

    def observe(v: View, moves: tuple[Move, ...]):
        troops = tuple(m for m in moves if m.card in VALUE) if v.phase == "play" else ()
        if troops:
            stats["turns"] += 1
            stats["baseline_current"] += sum(
                f.owner < 0 and len(f.sides[v.player]) == f.size for f in v.flags
            )
            wins, links = scan(v, troops, stats)
            expected = next(iter(wins[99]), None)
            if first_win(v, troops, stats) != expected:
                raise AssertionError("Different winning move")
            if expected and not wins[1]:
                examples.append(
                    dict(
                        seed=seed,
                        seat=seat,
                        turn=v.turn,
                        links=links,
                        first=[expected.card, expected.target],
                        owners=[f.owner for f in v.flags],
                    )
                )
        return base(v, moves)

    other = tactical if strong else greedy
    for seed in range(51000, 51000 + n):
        for seat in (0, 1):
            play(*((other, observe) if seat else (observe, other)), seed=seed)
    return dict(stats=dict(stats), examples=examples)


if __name__ == "__main__":
    report = {"greedy": audit(False, 128), "tactical": audit(True, 32)}
    (Path(__file__).with_name("results") / "sweep.json").write_text(
        json.dumps(report, indent=2) + "\n"
    )
