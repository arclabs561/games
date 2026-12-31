"""The players of rivals.json."""

import json
from pathlib import Path

BOOK = json.loads(Path(__file__).with_name("rivals.json").read_text())


PART = {"metamon": "metamon", "rules": "metamon", "foulplay": "foulplay", "birch": "birch", "hand": "engine"}  # fmt: skip


def names() -> list[str]:
    return [x for kind in PART for x in BOOK[kind]]


def part(rival: str) -> str:
    """What setup.sh has to prepare for it."""
    return next(p for kind, p in PART.items() if rival in BOOK[kind])


def saves(rival: str) -> list[tuple[str, int]]:
    """The folder and the number of each file of weights."""
    x = BOOK["metamon"][rival]
    return [tuple(y) for y in (x if isinstance(x[0], list) else [x])]
