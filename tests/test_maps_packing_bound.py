"""Check the finite exclusion against direct small-instance enumeration."""

import json
from itertools import product

import pytest

from maps import packing_bound as bound


@pytest.mark.parametrize("sizes", [(1, 1, 1, 1), (2, 1, 2, 1), (2, 2, 2, 2)])
@pytest.mark.parametrize("capacity", [2, 3, 4])
@pytest.mark.parametrize("budget", [0, 1, 2, 3, 4, 5])
def test_cut_enumeration_and_packing_against_all_assignments(sizes, capacity, budget):
    forest = [(0, 1, 2), (1, 2, 1)]  # Vertex 3 is a separate tree.
    edges = {(0, 1): 2, (1, 2): 1, (0, 2): 2, (2, 3): 1}
    expected = set()
    for assignment in product(range(2), repeat=4):
        if any(sum(sizes[v] for v in range(4) if assignment[v] == b) > capacity for b in range(2)):
            continue
        loss = sum(w for (a, b), w in edges.items() if assignment[a] != assignment[b])
        if loss <= budget:
            expected.add(
                sum(1 << i for i, (a, b, _) in enumerate(forest) if assignment[a] != assignment[b])
            )
    cuts = bound.forest_cuts(sizes, forest, capacity, budget)
    actual = {
        mask
        for masks in cuts.values()
        for mask in masks
        if bound.pack_cut(sizes, forest, edges, mask, capacity, 2, budget) is not None
    }
    assert actual == expected


def test_exact_certificate_and_attaining_witness():
    saved = json.loads(bound.OUT.read_text())
    assert bound.results() == saved
    assert saved["forest_cut_counts"] == {"10": 75, "11": 860}
    assert saved["examined"] == 935
    assert saved["packing_above_127"] is None
    assert saved["second_choice_upper_bound"] == 127
    neighbors = json.loads((bound.OUT.parent / "neighbors.json").read_text())
    choices = json.loads((bound.OUT.parent / "dividers.json").read_text())["two_choices"]["second"]
    packing = saved["attaining_packing"]
    assert sorted(v for shelf in packing for v in shelf) == list(range(42))
    shelves = [
        [name for v in shelf for name in neighbors["groups"][v]["members"]] for shelf in packing
    ]
    assert len(shelves) == 6
    assert max(map(len, shelves)) <= 24
    owner = {name: i for i, shelf in enumerate(shelves) for name in shelf}
    assert len(owner) == 139
    assert sum(owner[a] == owner[b] for a, b in neighbors["nearest"].items()) == 139
    assert sum(owner[a] == owner[b] for a, b in choices.items()) == 127
    assert choices["cadetblue"] == "lightslategray"
    assert owner["cadetblue"] != owner["lightslategray"]
    assert [len(row) for row in shelves] == [24, 23, 23, 23, 24, 22]
    from maps import repack

    requests = repack.inputs()[-1]
    assert sum(owner[a] == owner[b] for a, row in requests.items() for b in row) == 559
