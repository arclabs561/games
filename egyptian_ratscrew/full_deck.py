"""Check the ordinary-card obstruction in Christopher D. Long's six-trick loop.

The queues are mathematical witness data from the pinned source below. Replay
keeps physical cards distinct and records pairs that would invite a slap if
assigned the same ordinary rank. No claim of a shortest loop is checked here.

Run python -m egyptian_ratscrew.full_deck to rebuild the certificate record.
"""

import json
from collections import Counter, deque
from dataclasses import dataclass
from math import cos, pi, sin
from pathlib import Path

SOURCE = (
    "https://github.com/long-mathematics/beggar-my-neighbour-period/blob/"
    "ef6ef971219ccb06add5d70992cf99bbdf788a96/README.md#exact-witness"
)
HANDS = ("KCACCCCCQCCCQCACCCQKCACCCCCQCC", "CJCKCJCCAKCCCCCJCCCCJC")
RING = (6, 10, 34, 44, 16, 43, 48, 49, 25, 29, 30)
HELPERS = (3, 22, 40)


@dataclass(frozen=True)
class Loop:
    """One full return of physical cards, labeled from zero across both queues."""

    edges: frozenset[tuple[int, int]]
    ordinary: frozenset[int]
    tricks: int
    plays: int
    pattern_lengths: tuple[int, ...]


def replay(hands: tuple[str, str] = HANDS, limit: int = 20_000) -> Loop:
    """Replay without slaps. Reject a royal clash or failure to return in limit."""
    ranks = "".join(hands)
    if Counter(ranks) != {"C": 36, "J": 4, "Q": 4, "K": 4, "A": 4}:
        raise ValueError("Expected a full deck, with C for an ordinary card")
    cut = len(hands[0])
    queues = (deque(range(cut)), deque(range(cut, len(ranks))))
    initial = tuple(map(tuple, queues))
    who, plays, tricks = 0, 0, 0
    edges: set[tuple[int, int]] = set()
    pattern_lengths: list[int] = []
    pattern_found = False
    while plays < limit:
        pile: list[int] = []
        owed = 0
        while plays < limit:
            if not queues[who]:
                raise ValueError("A hand emptied before the loop returned")
            card = queues[who].popleft()
            for prev in pile[-2:]:
                if ranks[prev] == ranks[card]:
                    if ranks[card] != "C":
                        raise ValueError("A royal pair or sandwich already offers a slap")
                    edges.add((min(prev, card), max(prev, card)))
            pile.append(card)
            plays += 1
            if ranks[card] != "C":
                owed = "CJQKA".index(ranks[card])
                who = 1 - who
            elif owed:
                owed -= 1
                if owed == 0:
                    who = 1 - who
                    break
            else:
                who = 1 - who
        else:
            break
        queues[who].extend(pile)
        tricks += 1
        if not pattern_found:
            pattern_lengths.append(len(pile))
            pattern_found = (
                who == 0 and tuple("".join(ranks[i] for i in q) for q in queues) == hands
            )
        if who == 0 and tuple(map(tuple, queues)) == initial:
            return Loop(
                frozenset(edges),
                frozenset(i for i, rank in enumerate(ranks) if rank == "C"),
                tricks,
                plays,
                tuple(pattern_lengths),
            )
    raise ValueError("No physical-card return within the play limit")


def verify(loop: Loop, ring: tuple[int, ...] = RING, helpers: tuple[int, ...] = HELPERS) -> None:
    """Check the finite premise of the eleven-card obstruction, also under -O.

    Ring neighbors at distance one or two must have distinct ranks. A rank
    therefore occupies at most three of the eleven ring positions. Every rank
    used there needs a copy outside, and only three outside cards can supply
    such copies. At most three ranks can occur on the ring, covering at most
    nine positions. The eleven positions rule out a standard-deck assignment.
    """
    if len(ring) != 11 or len(set(ring)) != 11 or len(helpers) != 3 or len(set(helpers)) != 3:
        raise ValueError("The witness needs eleven ring cards and three distinct helpers")
    if set(ring) & set(helpers) or not (set(ring) | set(helpers)) <= loop.ordinary:
        raise ValueError("Ring and helpers must be disjoint ordinary cards")

    def conflict(a: int, b: int) -> bool:
        return tuple(sorted((a, b))) in loop.edges

    for k, card in enumerate(ring):
        if any(not conflict(card, ring[(k + step) % 11]) for step in (1, 2)):
            raise ValueError("A required ring conflict is missing")
        if any(not conflict(card, other) for other in loop.ordinary - set(ring) - set(helpers)):
            raise ValueError("An outside card could supply another copy")


def results() -> dict:
    """Recompute the small record read by the paper and checked in CI."""
    loop = replay()
    verify(loop)
    return {
        "source": SOURCE,
        "hands": list(HANDS),
        "first_player": 0,
        "labels": "zero-based positions in the concatenated queues",
        "pattern_trick_lengths": list(loop.pattern_lengths),
        "physical_tricks": loop.tricks,
        "physical_plays": loop.plays,
        "ordinary_conflicts": len(loop.edges),
        "ring": list(RING),
        "helpers": list(HELPERS),
    }


def drawing() -> str:
    """Draw the finite obstruction. Every edge shown requires different ranks."""
    xy = [(180 + 112 * sin(2 * pi * k / 11), 153 - 112 * cos(2 * pi * k / 11)) for k in range(11)]
    parts = [
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 360 430" role="img">',
        '<rect width="360" height="430" fill="white"/>',
        '<g font-family="sans-serif" text-anchor="middle" fill="#222">',
    ]
    for step, color in ((2, "#acb8c2"), (1, "#0072b2")):
        for k, (x, y) in enumerate(xy):
            a, b = xy[(k + step) % 11]
            parts.append(f'<path d="M{x:.3f},{y:.3f}L{a:.3f},{b:.3f}" stroke="{color}"/>')
    for label, (x, y) in zip(RING, xy, strict=True):
        parts += [
            f'<circle cx="{x:.3f}" cy="{y:.3f}" r="17" fill="white" stroke="#0072b2"/>',
            f'<text x="{x:.3f}" y="{y + 5:.3f}" font-size="16">{label}</text>',
        ]
    for label, x in zip(HELPERS, (90, 180, 270), strict=True):
        parts += [
            f'<rect x="{x - 23}" y="334" width="46" height="40" rx="4" fill="#edf2f7"/>',
            f'<text x="{x}" y="359" font-size="17">{label}</text>',
        ]
    parts += [
        '<text x="180" y="300" font-size="16">Eleven cards need at least four ranks.</text>',
        '<text x="180" y="326" font-size="15">Only possible outside copies</text>',
        '<text x="180" y="398" font-size="16">Three cards supply at most three.</text>',
        '<text x="180" y="424" font-size="15">Lines require different ranks.</text>',
        "</g></svg>",
    ]
    return "\n".join(parts) + "\n"


if __name__ == "__main__":
    out = Path(__file__).with_suffix(".json")
    out.write_text(json.dumps(results(), indent=2) + "\n")
    (out.parent / "figures" / "full-deck.svg").write_text(drawing())
    print(out)
