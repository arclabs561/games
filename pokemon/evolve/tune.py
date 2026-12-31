"""The numbers in a program that tuning may move, and the program with them moved.

A gene is one number that the program's author picked.
"""

import re

import numpy as np

# How far a number moves in one try, as a power of e.
STEP = 0.2
NUMBER = re.compile(r"(?<![\w.])\d*\.\d+(?![\w.])")


def genes(source: str) -> list[tuple[int, int]]:
    """Where each tunable number is: every decimal outside a comment."""
    out, at = [], 0
    for line in source.splitlines(keepends=True):
        code = line.split("//")[0]
        out += [(at + m.start(), at + m.end()) for m in NUMBER.finditer(code)]
        at += len(line)
    return out


def decimal(value: float) -> str:
    """Four digits, always with a point and never as `6e-05`, or `genes` would not see a number to change."""
    text = np.format_float_positional(value, precision=4, unique=False, fractional=False, trim="k")
    return text + "0" * text.endswith(".")


def build(source: str, places: list, moves: np.ndarray) -> str:
    """The program with every gene multiplied by e to its move."""
    out, last = [], 0
    for (a, b), z in zip(places, moves, strict=True):
        out += [source[last:a], decimal(float(source[a:b]) * float(np.exp(z)))]
        last = b
    return "".join(out) + source[last:]
