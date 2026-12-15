"""Replay the wrong-guess example and compare the two stored trees.

Run ``python -m mastermind.curiosities`` to refresh results/curiosities.json.
"""

import json
from collections import Counter
from pathlib import Path

from mastermind.optimal import Game, play, score, tree_from_json


def findings() -> dict:
    """Compute the examples using the stored strategies and every legal code."""
    codes = Game.codes_of(6, 4)
    rows = json.loads(Path(__file__).with_name("results").joinpath("optimal.json").read_text())
    trees = {row["limit"]: tree_from_json(row["tree"], codes) for row in rows["trees"]}
    turns = {limit: play(tree, codes) for limit, tree in trees.items()}
    node = trees[5]
    possible = codes
    history = []
    for _ in range(3):
        guess = codes[node[0]]
        possible = [secret for secret in possible if score(secret, guess) == (1, 1)]
        history.append({"guess": digits(guess), "remaining": len(possible)})
        node = node[1][1, 1]
    separating = [g for g in codes if len({score(s, g) for s in possible}) == len(possible)]
    probe = (0, 0, 5, 0)
    changes = Counter(b - a for a, b in zip(turns[12], turns[5], strict=True))
    weighted_secret = codes.index((4, 2, 3, 2))
    return {
        "history": history,
        "remaining": [digits(s) for s in possible],
        "probe": digits(probe),
        "replies": [list(score(s, probe)) for s in possible],
        "separating_guesses": len(separating),
        "separating_candidates": len(set(separating).intersection(possible)),
        "guess_changes": {str(k): v for k, v in sorted(changes.items())},
        "totals": [sum(turns[12]), sum(turns[5])],
        "double_5343_totals": [sum(turns[k]) + turns[k][weighted_secret] for k in (12, 5)],
    }


def digits(code: tuple[int, ...]) -> str:
    """Display zero-based colors as the digits used in the README."""
    return "".join(str(c + 1) for c in code)


if __name__ == "__main__":
    Path(__file__).with_name("results").joinpath("curiosities.json").write_text(
        json.dumps(findings(), indent=2) + "\n"
    )
