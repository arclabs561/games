"""Which typing wins when one attack becomes more common?

uv run python -m pokemon.defense

One hit of each of the 18 types, plus x Ground hits, x >= 0. Sum type
multipliers with all other damage factors fixed. Keep exact line crossings.
"""

import json
from fractions import Fraction
from itertools import combinations
from pathlib import Path

from pokemon.scoring import by_typing, incoming, pokemon_table

OUT = Path(__file__).with_name("results") / "ground-defense.json"


def ground_lines(generation: int = 7):
    """Each available typing's intercept and Ground multiplier, both exact."""
    return {
        t: (sum(hits.values(), Fraction()), hits["ground"])
        for t in sorted(by_typing(pokemon_table(generation)))
        for hits in [incoming(t)]
    }


def winners(lines, x: Fraction):
    """All typings with the least incoming total at this extra Ground weight."""
    totals = {t: a + b * x for t, (a, b) in lines.items()}
    best = min(totals.values())
    return tuple(t for t, total in totals.items() if total == best)


def envelope(lines):
    """Intervals of constant winners for x >= 0, with boundary ties recorded.

    Lines can exchange order only at their exact intersections. Testing between
    consecutive crossings establishes the winners throughout each open interval.
    The last interval has no upper endpoint. Equal lines stay tied throughout.
    """
    crossings = {Fraction()}
    for (a, b), (c, d) in combinations(lines.values(), 2):
        if b != d:
            x = (c - a) / (b - d)
            if x > 0:
                crossings.add(x)
    points = sorted(crossings)
    intervals = []
    for i, lo in enumerate(points):
        hi = points[i + 1] if i + 1 < len(points) else None
        best = winners(lines, (lo + hi) / 2 if hi is not None else lo + 1)
        at_boundary = winners(lines, lo)
        if intervals and intervals[-1][2] == best and at_boundary == best:
            intervals[-1] = (intervals[-1][0], hi, best, intervals[-1][3])
        else:
            intervals.append((lo, hi, best, at_boundary))
    return intervals


def findings():
    """The whole envelope and the finite premises of the short dominance proof."""
    lines = ground_lines()
    fairy, flying = ("fairy", "steel"), ("flying", "steel")
    rest = [v for t, v in lines.items() if t not in (fairy, flying)]
    return {
        "generation": 7,
        "chart_generation": 6,
        "typings": len(lines),
        "steel_fairy": list(map(str, lines[fairy])),
        "steel_flying": list(map(str, lines[flying])),
        "other_typings_minimum_intercept": str(min(a for a, _ in rest)),
        "minimum_ground_multiplier": str(min(b for _, b in lines.values())),
        "intervals": [
            {
                "from": str(lo),
                "until": str(hi) if hi is not None else None,
                "winners_inside": [list(t) for t in best],
                "winners_at_start": [list(t) for t in boundary],
            }
            for lo, hi, best, boundary in envelope(lines)
        ],
    }


if __name__ == "__main__":
    result = findings()
    OUT.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))
