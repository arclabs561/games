"""Independent solver checks for the explicit twenty-solution certificate."""

import json
from itertools import permutations, product
from pathlib import Path

from drive_ya_nuts.classes import count_rings, rename
from drive_ya_nuts.difficulty import solutions
from drive_ya_nuts.figures import edge
from drive_ya_nuts.twenty import NUTS, findings


def test_twenty_certificate():
    result = findings()
    assert result == json.loads(
        (Path(__file__).parents[1] / "drive_ya_nuts/twenty.json").read_text()
    )
    assert len(result["rings"]) == 20
    assert count_rings(NUTS, 6) == solutions(list(NUTS)) == 20
    assert len({tuple(r) for r in result["rings"]}) == 20
    assert all(sorted(r) == list(range(7)) for r in result["rings"])
    assert result["center_counts"] == [0, 3, 3, 3, 4, 3, 4]
    assert result["before_3"] == [2, 4, 6]
    assert result["after_4"] == [1, 3, 5]
    assert result["orbit_size"] == 360
    assert result["stabilizer"] == [[1, 2, 3, 4, 5, 6], [4, 5, 6, 1, 2, 3]]


def test_flipping_repairs_every_corner_but_cannot_complete_the_path():
    layers = findings()["reversible_rim"]
    assert layers[-2:] == [["FCDeb", "GCDeb", "GFdBE"], []]
    # Use the drawing's edge coordinates, including the seam back to the first nut.
    fits = set()
    for rim in permutations(NUTS[1:]):
        for flips in product((False, True), repeat=6):
            pieces = [nut[::-1] if f else nut for nut, f in zip(rim, flips, strict=True)]
            turns = [i + 3 - nut.index(i + 1) for i, nut in enumerate(pieces)]
            matched = {
                i
                for i in range(6)
                if edge(pieces[i], turns[i], i + 2)
                == edge(pieces[(i + 1) % 6], turns[(i + 1) % 6], i + 5)
            }
            fits.update(matched)
            assert not set(range(5)) <= matched
    assert fits == set(range(6))


def test_forbidden_center_obstruction_on_physical_edges():
    """Every ordered choice at center sides 3 and 4 fails their shared edge."""
    for left, right in permutations(NUTS[1:], 2):
        left_turn = next(t for t in range(6) if edge(left, t, 5) == 3)
        right_turn = next(t for t in range(6) if edge(right, t, 0) == 4)
        assert edge(left, left_turn, 4) != edge(right, right_turn, 1)
    # The illustrated pair B, C has the printed mismatch, not its mirror image.
    assert edge(NUTS[1], 3, 4) == 2
    assert edge(NUTS[2], 2, 1) == 5


def test_the_two_inward_labels_pair_every_solution():
    # A three-piece corner needs a common label on the third edge.
    for a, b in ((3, 4), (6, 1)):
        before = {r[r.index(a) - 1] for r in NUTS[1:]}
        after = {r[(r.index(b) + 1) % 6] for r in NUTS[1:]}
        assert before.isdisjoint(after)

    swap = (4, 5, 6, 1, 2, 3)
    images = [NUTS.index(rename(swap, nut)) for nut in NUTS]
    assert images == [0, 5, 3, 2, 6, 1, 4]
    # Index each rim by the inward label, so rotating the entire board has no effect.
    full = {
        (c, tuple(rim[NUTS[c].index(x)] for x in range(1, 7))) for c, *rim in findings()["rings"]
    }
    # Check just the 6 × 5! orders with A facing 2, using the drawing's geometry.
    half = set()
    for c, *others in permutations(range(1, 7)):
        labels = NUTS[c]
        rim = others.copy()
        rim.insert(labels.index(2), 0)
        turns = [d + 3 - NUTS[j].index(labels[d]) for d, j in enumerate(rim)]
        if all(
            edge(NUTS[rim[d]], turns[d], d + 2)
            == edge(NUTS[rim[(d + 1) % 6]], turns[(d + 1) % 6], d + 5)
            for d in range(6)
        ):
            half.add((c, tuple(rim[labels.index(x)] for x in range(1, 7))))
    twins = {(images[c], tuple(images[rim[x - 1]] for x in swap)) for c, rim in half}
    assert len(half) == len(twins) == 10
    assert all(rim[4] == 0 for _, rim in twins)
    assert half | twins == full
