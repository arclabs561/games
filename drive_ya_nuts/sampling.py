"""Uniqueness depends on how the box is filled.

Run ``python -m drive_ya_nuts.sampling`` to refresh sampling.json.
"""

import csv
import json
from pathlib import Path


def populations(counts: dict[int, int]) -> dict[str, int]:
    """Count the tickets for three ways to draw a puzzle from a histogram."""
    return {
        "unique": counts.get(1, 0),
        "all_sets": sum(counts.values()),
        "solvable_sets": sum(n for k, n in counts.items() if k > 0),
        "solved_arrangements": sum(k * n for k, n in counts.items()),
    }


def findings() -> dict[str, int]:
    """Read the exact distinct-piece table and compute each denominator."""
    with Path(__file__).with_name("exact_counts.csv").open() as stream:
        counts = {int(r["solutions"]): int(r["sets"]) for r in csv.DictReader(stream)}
    return populations(counts)


if __name__ == "__main__":
    Path(__file__).with_name("sampling.json").write_text(json.dumps(findings(), indent=2) + "\n")
