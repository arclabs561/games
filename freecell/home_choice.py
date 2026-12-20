"""Recheck Keller's deal 5319 example: taking every home move destroys a one-cell win.

The source identifies 3D and 4H as alternative cards to retain. Search for the
winning lines with the two existing solvers. List the losing continuation with
literal columns and no automatic moves. Tests check it with the other move engine.
"""

import json
from pathlib import Path

from freecell import native
from freecell.brute import successors
from freecell.deals import ms_deal, name
from freecell.rules import Rules, apply, moves, replay, start
from freecell.solver import solve

DEAL = 5319
RULES = Rules(cells=1)
RESULTS = Path(__file__).parent / "results" / "home-choice-5319.json"
SOURCE = "https://www.solitairelaboratory.com/fcfaq.html"


def home_prefix():
    """Take every available home move, breaking ties by the move generator's order."""
    pos = start(RULES, ms_deal(DEAL))
    line = []
    while True:
        found = next(((m, p) for m, p in moves(RULES, pos) if m[1] == "home"), None)
        if found is None:
            return pos, line
        move, pos = found
        line.append(move)


def losing_positions():
    """All literal positions after the ten home moves, with no symmetry or pruning."""
    pos, _ = home_prefix()
    first = tuple(tuple(col) for col in pos[0]), tuple(pos[1]), pos[2]
    seen = {first}
    queue = [first]
    for state in queue:
        for nxt in successors(state, 1):
            if nxt not in seen:
                seen.add(nxt)
                queue.append(nxt)
    return seen


def forced_lines():
    """After filling the cell, follow each forced continuation to a dead end."""
    root, _ = home_prefix()
    seen = {root}
    lines = {}
    for (card, dest), pos in moves(RULES, root):
        if dest != "cell":
            raise ValueError("expected only moves into the empty cell")
        line = []
        while True:
            if pos in seen or pos[1] != bytes([card]):
                raise ValueError("expected disjoint lines with the first card trapped")
            seen.add(pos)
            choices = list(moves(RULES, pos))
            if not choices:
                break
            if len(choices) != 1:
                raise ValueError("a second decision is possible")
            move, pos = choices[0]
            line.append(move)
        lines[name(card)] = line
    return lines


def hold_back(line):
    """Which initially available card stays out in the winning line's first nine moves?"""
    pos = start(RULES, ms_deal(DEAL))
    for m in line[:9]:
        if m[1] != "home":
            raise ValueError("winning prefix must consist of nine home moves")
        pos = apply(RULES, pos, m)
    options = [c for (c, dest), _ in moves(RULES, pos) if dest == "home"]
    if len(options) != 1:
        raise ValueError("expected one available home move to decline")
    return name(options[0])


def results():
    """Recompute the witnesses, then check both wins before recording them."""
    layout = ms_deal(DEAL)
    a = solve(RULES, layout, budget=20_000, seed=2)
    b = native.run([native.ms_problem(DEAL, 1)], budget=500_000, autoplay=True)[0]
    wins = []
    for label, answer in (("A", a), ("B", b)):
        if answer.verdict != "won" or not replay(RULES, layout, answer.line):
            raise ValueError(f"Solver {label} supplied no valid win")
        wins.append({"solver": label, "hold": hold_back(answer.line), "line": answer.line})
    if {w["hold"] for w in wins} != {"3D", "4H"}:
        raise ValueError("the two lines must retain the two different supports")
    seen = losing_positions()
    return {
        "deal": DEAL,
        "cells": RULES.cells,
        "source": SOURCE,
        "home_prefix": [name(c) for c, _ in home_prefix()[1]],
        "reachable": len(seen),
        "forced": forced_lines(),
        "foundations": sorted({s[2] for s in seen}),
        "wins": wins,
    }


if __name__ == "__main__":
    record = results()
    RESULTS.write_text(json.dumps(record, indent=2) + "\n")
    print(f"After {len(record['home_prefix'])} home moves: {record['reachable']} positions")
    for win in record["wins"]:
        print(f"Retain {win['hold']}: won in {len(win['line'])} single-card moves")
