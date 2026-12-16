"""One Chance turn against different numbers of independent opponents.

Run python -m yahtzee.field to write results/field.json. Each opponent plays
for the highest mean under this repository's rules. Only a strict win counts.
"""

import json
from pathlib import Path

import numpy as np

from yahtzee.rules import OFFICIAL, bonus, score
from yahtzee.solver import Tables
from yahtzee.target import optimal_distribution

ROLL = (1, 1, 1, 1, 6)
TOTAL = 230
OUT = Path(__file__).parent / "results" / "field.json"


def comparison() -> dict:
    """Check every keep on the last reroll, including keeping all five dice."""
    tables = Tables(OFFICIAL)
    scores = np.array([TOTAL + score(r, "chance") + bonus(OFFICIAL, r, True) for r in tables.rolls])
    distribution = optimal_distribution()
    below = np.r_[0.0, np.cumsum(distribution)[:-1]]
    legal = np.unique(tables.subkeeps[tables.rolls.index(ROLL)])
    mean = tables.P @ scores
    chances = {m: tables.P @ below[scores] ** m for m in (1, 3, 9)}
    rows = [
        {
            "keep": list(tables.keeps[k]),
            "mean_final_score": float(mean[k]),
            "strict_win": {str(m): float(v[k]) for m, v in chances.items()},
        }
        for k in legal
    ]
    return {
        "total_before_chance": TOTAL,
        "roll": list(ROLL),
        "rerolls_left": 1,
        "yahtzee_box": 50,
        "opponent": "independent optimal-for-mean scores from distribution.csv",
        "ties": "not a strict win",
        "keeps": rows,
        "best": {
            str(m): list(tables.keeps[legal[np.argmax(v[legal])]]) for m, v in chances.items()
        },
    }


if __name__ == "__main__":
    OUT.write_text(json.dumps(comparison(), indent=2) + "\n")
