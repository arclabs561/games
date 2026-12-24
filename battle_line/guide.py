"""Print the shortest finalist within a validation score budget, in percentage points."""

import argparse
import json
from pathlib import Path

from .compress import frontier, select
from .short import BOOK


def guide(points: float) -> str:
    data = json.loads((Path(__file__).with_name("results") / "compression.json").read_text())
    chosen = select(data["validation"], points / 100)
    lines = ["Bits   Validation   Priorities against greedy"]
    for r in frontier(data["validation"]):
        mark = "*" if r == chosen else " "
        lines.append(
            f"{mark}{r['bits']:3}   {r['score']:10.2%}   {', '.join(r['program']) or '(default)'}"
        )
    lines += ["", "Consider only Troop plays. Keep all ties at each step."]
    lines.extend(f"{i}. {BOOK[k][1]}" for i, k in enumerate(chosen["program"], 1))
    lines += [
        "Break remaining ties by oldest card, then leftmost flag.",
        "Pass if blocked. Claim every provable flag from left to right.",
        "Draw Troops whenever possible. Never play Tactics.",
    ]
    return "\n".join(lines)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--give-up", type=float, default=5, metavar="POINTS")
    args = parser.parse_args()
    if not 0 <= args.give_up <= 100:
        parser.error("Expected 0 to 100 percentage points")
    print(guide(args.give_up))
