"""The numbers in a program that tuning may move, and the program with them moved.

A gene is one number that the program's author picked. Facts of the game are not genes.
"""

import re

import numpy as np

# How far a number moves in one try, as a power of e.
STEP = 0.2
# Paralysis speed, critical hits, damage rolls and healing amounts are rules of the game.
FACTS = ('=== "par" ? 0.25', "const crit", "const pko", "const back", "0.92", "key: j.heal.id")
# Exact numbers only: a gene that drifts to 0.92493 is still a gene.
FACT = re.compile("(?:" + "|".join(map(re.escape, FACTS)) + r")(?!\d)")
NUMBER = re.compile(r"(?<![\w.])\d*\.\d+(?![\w.])")


def genes(source: str) -> list[tuple[int, int]]:
    """Where each tunable number is. Only the decision itself is open, not the damage formula."""
    # A general player holds no facts of the game, so all of its numbers are open.
    out, at, inside = [], 0, bool(re.search(r"\bexports\b[^;]*\bact\b", source))
    for line in source.splitlines(keepends=True):
        inside = inside or line.startswith(("function plan(", "function choose("))
        code = line.split("//")[0]
        if inside and not FACT.search(code):
            out += [(at + m.start(), at + m.end()) for m in NUMBER.finditer(code)]
        at += len(line)
    return out


def decimal(value: float) -> str:
    """Four digits, always with a point and never as `6e-05`, or `genes` would not see a number to change.

    Zeros at the end stay: `0.92` is a fact of the game and could never change again, `0.9200` can.
    """
    text = np.format_float_positional(value, precision=4, unique=False, fractional=False, trim="k")
    return text + "0" * text.endswith(".")


def build(source: str, places: list, moves: np.ndarray) -> str:
    """The program with every gene multiplied by e to its move."""
    out, last = [], 0
    for (a, b), z in zip(places, moves, strict=True):
        out += [source[last:a], decimal(float(source[a:b]) * float(np.exp(z)))]
        last = b
    return "".join(out) + source[last:]
