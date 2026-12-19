"""A small certificate for the set with twenty solutions.

Run ``python -m drive_ya_nuts.twenty`` to refresh twenty.json.
"""

import json
from itertools import permutations
from pathlib import Path

from drive_ya_nuts.classes import rename, renamings

NUTS = (
    (1, 2, 3, 4, 5, 6),
    (1, 2, 3, 5, 6, 4),
    (1, 2, 3, 6, 4, 5),
    (1, 2, 4, 5, 6, 3),
    (1, 2, 5, 6, 4, 3),
    (1, 4, 5, 6, 2, 3),
    (1, 6, 4, 5, 2, 3),
)


def arrangements() -> list[list[int]]:
    """Try every center and outer order, fixing the center's rotation."""
    rings = []
    for c, center in enumerate(NUTS):
        for outer in permutations(i for i in range(7) if i != c):
            # Turn each outer nut so that its first entry faces the center.
            turned = []
            for i, j in enumerate(outer):
                nut = NUTS[j]
                turn = nut.index(center[i])
                turned.append(nut[turn:] + nut[:turn])
            if all(turned[i][-1] == turned[(i + 1) % 6][1] for i in range(6)):
                rings.append([c, *outer])
    return rings


def reversible_rim() -> list[list[str]]:
    """Allow mirror images on the rim. Keep A fixed and stop at the first empty layer."""
    paths = [("", frozenset(), None)]
    layers = []
    for inward in NUTS[0]:
        extensions = []
        for path, used, needed in paths:
            for name, nut in zip("BCDEFG", NUTS[1:], strict=True):
                if name in used:
                    continue
                for label, row in [(name, nut), (name.lower(), nut[::-1])]:
                    i = row.index(inward)
                    if needed is None or row[(i + 1) % 6] == needed:
                        extensions.append((path + label, used | {name}, row[i - 1]))
        paths = extensions
        layers.append([path for path, _, _ in paths])
        if not paths:
            break
    return layers


def findings() -> dict:
    """List the rings, center frequencies, renaming orbit and parity obstruction."""
    rings = arrangements()
    orbit = {tuple(sorted(rename(g, nut) for nut in NUTS)) for g in renamings(6)}
    stabilizer = [
        list(g) for g in renamings(6) if tuple(sorted(rename(g, nut) for nut in NUTS)) == NUTS
    ]
    return {
        "nuts": [list(nut) for nut in NUTS],
        "rings": rings,
        "center_counts": [sum(r[0] == i for r in rings) for i in range(7)],
        "orbit_size": len(orbit),
        "stabilizer": stabilizer,
        "before_3": sorted({nut[nut.index(3) - 1] for nut in NUTS[1:]}),
        "after_4": sorted({nut[(nut.index(4) + 1) % 6] for nut in NUTS[1:]}),
        "reversible_rim": reversible_rim(),
    }


if __name__ == "__main__":
    Path(__file__).with_name("twenty.json").write_text(json.dumps(findings(), indent=2) + "\n")
