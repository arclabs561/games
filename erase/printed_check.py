"""Separate check by dealing physical cards and playing moves, with no value grouping."""

import json
from collections import Counter
from itertools import combinations
from pathlib import Path
from random import Random

r = Random(7321)
deck = list(range(11)) * 4


def left(cards, center, policy):
    live = set(range(7))
    own = [{i, j} for i, j in combinations(range(7), 2) if cards[i] + cards[j] == 10]
    table = [{i} for i in range(7) for c in center if cards[i] + c == 10]
    moves = table + own if policy == "center" else own + table
    if policy == "random":
        r.shuffle(moves)
    # A shuffled list of all initial moves, skipping blocked moves, picks
    # uniformly among still legal pairs since no new pair can become legal.
    for m in moves:
        if m <= live:
            live -= m
    return len(live)


def check(games=50000):
    """Check the exact rates with fresh physical deals, seed 7321."""
    r.seed(7321)
    targets = json.loads(Path(__file__).with_name("printed_match.json").read_text())
    wins = Counter()
    ties = Counter()
    for _ in range(games):
        a = 0
        b = Counter()
        for _ in range(5):
            draw = r.sample(deck, 18)
            center = draw[14:]
            a += left(draw[:7], center, "hand")
            for strategy in targets:
                b[strategy] += left(draw[7:14], center, strategy)
        for s in targets:
            wins[s] += a < b[s]
            ties[s] += a == b[s]
    for s, rows in targets.items():
        print("opponent", s, "wins", wins[s], "ties", ties[s], "in", games)
        for observed, key in ((wins[s], "win"), (ties[s], "tie")):
            rate = rows[-1][key]
            assert abs(observed - games * rate) < 5 * (games * rate * (1 - rate)) ** 0.5


if __name__ == "__main__":
    check()
