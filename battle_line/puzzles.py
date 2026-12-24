"""A shared completion and a shortest forced standstill, with replayable deals."""

import json
from collections.abc import Sequence
from itertools import combinations
from pathlib import Path

from .game import Game, Move
from .rules import COLORS, TACTICS, TROOPS


def wedges():
    # Map each potentially useful pair to its completing cards.
    by_pair = {}
    for color in COLORS:
        for start in range(1, 9):
            triple = {color + str(n) for n in range(start, start + 3)}
            for pair in combinations(sorted(triple), 2):
                by_pair.setdefault(pair, set()).update(triple - set(pair))
    live = [0, 0]
    collisions = [0, 0]
    for a, left in by_pair.items():
        for b, right in by_pair.items():
            if set(a).intersection(b):
                continue
            visible = set(a + b)
            for blocker in (None, *TROOPS):
                if blocker in visible:
                    continue
                x = (left - visible) - {blocker}
                y = (right - visible) - {blocker}
                if x and y:
                    k = int(blocker is not None)
                    live[k] += 1
                    if len(x | y) == 1:
                        collisions[k] += 1
    return dict(live=live, impossible=collisions)


def check_triples():
    """Check every one-color layout up to flag permutation, including unavailable ranks."""
    ranks = frozenset(range(1, 11))

    def layouts(left, pairs):
        yield pairs
        for a, b in combinations(sorted(left), 2):
            if b - a <= 2:
                yield from layouts({n for n in left if n > a and n != b}, (*pairs, (a, b)))

    def possible(outs, taken=frozenset()):
        return not outs or any(possible(outs[1:], taken | {x}) for x in outs[0] - taken)

    counts = [0] * 6
    minimal = [0] * 6
    for pairs in layouts(ranks, ()):
        if not pairs:
            continue
        unused = sorted(ranks.difference(*pairs))
        for mask in range(1 << len(unused)):
            pool = {x for i, x in enumerate(unused) if mask >> i & 1}
            outs = tuple({x for x in pool if max(x, b) - min(x, a) == 2} for a, b in pairs)
            counts[len(pairs)] += 1
            if possible(outs):
                continue
            if all(possible(sub) for sub in combinations(outs, len(pairs) - 1)):
                minimal[len(pairs)] += 1
    return dict(layouts=counts, minimal_failures=minimal)


def stack(
    g: Game, first: Sequence[str], second: Sequence[str], troop_draws: list[str], tactics: list[str]
):
    """Specify top-first order for the two standard hands and a prefix of each pile."""
    g.hands = [list(first), list(second)]
    used = [*first, *second, *troop_draws]
    if (
        len(first) != 7
        or len(second) != 7
        or len(used) != len(set(used))
        or not set(used) <= set(TROOPS)
    ):
        raise ValueError("Invalid deal")
    if len(tactics) != len(set(tactics)) or not set(tactics) <= set(TACTICS):
        raise ValueError("Invalid Tactics pile")
    g.decks = [
        list(reversed(troop_draws + [c for c in TROOPS if c not in used])),
        list(reversed(tactics + [c for c in TACTICS if c not in tactics])) if g.tactics else [],
    ]


def move(g: Game, m: Move, pile: str = "troop"):
    g.step(m)
    while g.winner is None and g.phase == "claim":
        g.step(g.legal()[0])  # take every possible claim
    if g.phase == "draw" and g.winner is None:
        g.step(Move(pile))


def standstill(*, before_draw: bool = False):
    g = Game()
    low = [
        (c + str(n), 2 * i)
        for i in range(5)
        for c, n in zip(COLORS[i:] + COLORS[:i], (1, 3, 5), strict=False)
    ]
    high = [(c + str(n), 2 * i + 1) for i, c in enumerate(COLORS[:4]) for n in (8, 9, 10)]
    high.extend([("R2", 0), ("Fog", 8)])
    draws = []
    for i in range(15):
        if i < 8:
            draws.append(low[i + 7][0])
        else:
            draws.append("P" + str((2, 4, 6, 7, 8, 9, 10)[i - 8]))
        if i < 6:
            draws.append(high[i + 7][0])
    stack(g, [c for c, _ in low[:7]], [c for c, _ in high[:7]], draws, ["Fog"])
    for i, play in enumerate(low):
        move(g, Move(*play))
        if i < len(high):
            if before_draw and i == 13:
                g.step(Move(*high[i]))
                g.step(Move("done"))
                return g
            move(g, Move(*high[i]), "troop" if i < 6 else "tactic")
    return g


def double_claim():
    g = Game()
    # The two red pairs are separated by an already claimed flag.
    stack(
        g,
        ["G8", "G9", "G10", "B7", "O7", "P7", "B8"],
        ["R1", "R2", "R4", "R5", "R6", "Y1", "Y2"],
        ["O8", "R10", "P8", "G2", "R3"],
        [],
    )
    first = [
        ("G8", 1),
        ("G9", 1),
        ("G10", 1),
        ("B7", 0),
        ("O7", 0),
        ("P7", 0),
        ("B8", 2),
        ("O8", 2),
        ("P8", 2),
    ]
    second = [
        ("R1", 0),
        ("R2", 0),
        ("R4", 2),
        ("R5", 2),
        ("R6", 3),
        ("Y1", 4),
        ("Y2", 5),
        ("R10", 6),
        ("G2", 7),
    ]
    for a, b in zip(first, second, strict=True):
        move(g, Move(*a))
        move(g, Move(*b))
    return g


def six_claims():
    """Six new proofs before any claims. The first three claims suffice to win."""
    g = Game(tactics=False)
    a = "B7 O7 P7 B8 O8 P8 G4 G6 G9 B3 O10 Y6 O3 B10 P6 P3 Y10 B6".split()
    b = "R1 R2 R4 R5 G3 Y3 B1 G2 G1 Y2 Y1 B2 R6 O1 P1 O2 P2 O4".split()
    draws = [c for pair in zip(a[7:], b[7:], strict=True) for c in pair] + ["R3"]
    stack(g, a[:7], b[:7], draws, [])
    for i, c in enumerate(b):
        move(g, Move(a[i], i // 3))
        move(g, Move(c, i // 2))
    if list(g.claims()):
        raise ValueError("Earlier proof")
    g.step(Move("R3", 8))
    return g


def eight_claims():
    """All eight other flags become provable in the same claim phase."""
    g = Game()
    a = "B7 O7 Alexander B8 O8 Cavalry G4 G9 Shields B3 O10 Y6 O3 B10 P6 P3 Y10 B6 B4 Y7 G10 O5 P9 G8 R3".split()
    # G5 is a spare draw. Scout ends the play sequence for this seat.
    b = "R1 R2 Fog R4 R5 Mud G3 Y3 B1 G2 G1 Y2 Y1 O2 O1 P2 P1 B2 R6 Y4 Redeploy P4 O4 Scout G5".split()
    # Draw each player's Tactics first, then their remaining Troops in play order.
    troops = [[c for c in cards if c in TROOPS] for cards in (a, b)]
    queues = [
        [c for c in cards if c in TACTICS] + hand[7:]
        for cards, hand in zip((a, b), troops, strict=True)
    ]
    order = [c for pair in zip(*queues, strict=True) for c in pair]
    stack(
        g,
        troops[0][:7],
        troops[1][:7],
        [c for c in order if c in TROOPS],
        [c for c in order if c in TACTICS],
    )
    # Zero-based. Fog and Mud go to the far end before the next wild is played.
    targets = (0, 0, 8, 1, 1, 8, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7, 8, 8, -1, 8, 8, -1)
    for i, target in enumerate(targets):
        move(g, Move(a[i], i // 3), "tactic" if i < 3 else "troop")
        m = Move("Redeploy", -1, 8, "Y4") if b[i] == "Redeploy" else Move(b[i], target)
        move(g, m, "tactic" if i < 4 else "troop")
    for _ in range(3):
        g.step(Move("troop"))
    for _ in range(2):
        g.step(Move(g.hands[1][-1]))
    g.step(Move("done"))
    if list(g.claims()):
        raise ValueError("Earlier proof")
    g.step(Move("R3", 8))
    return g


def report():
    g = standstill()
    turns = g.turn - 1
    for _ in range(2):
        if g.legal() != (Move("pass"),) or list(g.claims()):
            raise ValueError("Not forced")
        move(g, Move("pass"))
    h = double_claim()
    if list(h.claims()):
        raise ValueError("Early proof")
    move(h, Move("R3", 8))
    return dict(
        with_tactics=[m.target for m in eight_claims().claims()],
        new_claims=[m.target for m in six_claims().claims()],
        wedges=wedges(),
        triples=check_triples(),
        turns=turns,
        stalled=g.stalled,
        flags=[f.owner for f in h.flags],
        winner=h.winner,
        standstill_deal=[
            (e.player, e.move.card, e.move.target) for e in g.history if e.phase == "play"
        ],
    )


if __name__ == "__main__":
    (Path(__file__).with_name("results") / "puzzles.json").write_text(
        json.dumps(report(), indent=2) + "\n"
    )
