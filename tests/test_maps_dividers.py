"""Independent divider enumeration and an intact-component packing certificate."""

import json
import math
from bisect import bisect_right
from itertools import combinations, combinations_with_replacement

import pytest

from maps import colors, data, dividers


@pytest.mark.parametrize("total,count,capacity", [(6, 3, 3), (7, 3, 3), (3, 3, 1), (8, 2, 3)])
def test_size_generator_matches_direct_cut_positions(total, count, capacity):
    expected = set()
    for cuts in combinations(range(1, total), count - 1):
        boundaries = (0, *cuts, total)
        sizes = tuple(b - a for a, b in zip(boundaries, boundaries[1:], strict=False))
        if max(sizes) <= capacity:
            expected.add(sizes)
    assert set(dividers.splits(total, count, capacity)) == expected


def test_small_directed_example_and_packing_failure():
    nearest = {"a": "b", "b": "a", "c": "b", "d": "e", "e": "d"}
    result = dividers.fixed_order(list("abcde"), nearest, count=2, capacity=3)
    assert result["feasible_splits"] == 2
    assert result["minimum"]["kept"] == 4
    assert result["maximum"]["kept"] == 5
    groups = [list("ab"), list("cd"), list("ef"), list("gh")]
    with pytest.raises(ValueError, match="no intact-group"):
        dividers.pack_groups(groups, (3, 5))
    assert dividers.pack_groups(groups, (4, 4)) == [[0, 1], [2, 3]]


def test_all_252_splits_independently_and_saved_extremes():
    source = json.loads((dividers.OUT.parent / "neighbors.json").read_text())
    saved = json.loads(dividers.OUT.read_text())
    assert saved["books"] == 139 and saved["shelves"] == 6 and saved["capacity"] == 24
    for label, expected in [
        ("shortest", (125, 132)),
        ("constrained", (125, 133)),
        ("1D SOM", (120, 132)),
    ]:
        order = source["orders"][label]["order"]
        positions = {name: i for i, name in enumerate(order)}

        def count(cuts, positions=positions):
            return sum(
                bisect_right(cuts, positions[a]) == bisect_right(cuts, positions[b])
                for a, b in source["nearest"].items()
            )

        # Distribute five unused slots among six shelves, independently of splits().
        scores = []
        layouts = set()
        for empty in combinations_with_replacement(range(6), 5):
            sizes = tuple(24 - empty.count(i) for i in range(6))
            cuts = [sum(sizes[:i]) for i in range(1, 6)]
            layouts.add(sizes)
            scores.append(count(cuts))
        row = saved["fixed_orders"][label]
        assert len(layouts) == len(scores) == row["feasible_splits"] == 252
        assert (min(scores), max(scores)) == expected
        for key, score in zip(("minimum", "maximum"), expected, strict=True):
            witness = row[key]
            assert tuple(witness["sizes"]) in layouts
            assert witness["breaks_after"] == [sum(witness["sizes"][:i]) for i in range(1, 6)]
            assert witness["kept"] == count(witness["breaks_after"]) == score
            assert [len(section) for section in witness["sections"]] == witness["sizes"]
            assert [name for section in witness["sections"] for name in section] == order


def test_42_components_fit_intact_and_keep_every_directed_choice():
    source = json.loads((dividers.OUT.parent / "neighbors.json").read_text())
    saved = json.loads(dividers.OUT.read_text())["reordered"]
    nearest = source["nearest"]
    graph = {name: set() for name in nearest}
    for a, b in nearest.items():
        graph[a].add(b)
        graph[b].add(a)
    components = set()
    unseen = set(graph)
    while unseen:
        start = min(unseen)
        component, pending = set(), [start]
        while pending:
            node = pending.pop()
            if node in component:
                continue
            component.add(node)
            pending.extend(graph[node] - component)
        unseen -= component
        components.add(frozenset(component))
    groups = [frozenset(group["members"]) for group in source["groups"]]
    assert set(groups) == components
    assert len(groups) == saved["group_count"] == 42
    sections = saved["sections"]
    assert [len(section) for section in sections] == saved["sizes"] == [23, 23, 23, 23, 23, 24]
    assert sorted(name for section in sections for name in section) == sorted(nearest)
    for group in components:
        assert sum(group <= set(section) for section in sections) == 1
    for a, b in nearest.items():
        assert any(a in section and b in section for section in sections)
    assert saved["kept"] == saved["upper_bound"] == 139
    assert sorted(i for indices in saved["group_indices"] for i in indices) == list(range(42))
    for indices, section in zip(saved["group_indices"], sections, strict=True):
        assert set(section) == set().union(*(groups[i] for i in indices))
    assert saved["order"] == [name for section in sections for name in section]
    ref = source["orders"]["shortest"]
    palette = dict(zip(ref["order"], ref["palette"], strict=True))
    assert saved["palette"] == [palette[name] for name in saved["order"]]
    assert saved["breaks_after"] == [23, 46, 69, 92, 115]


def test_second_choices_force_a_group_too_large_for_one_shelf():
    names, palette = data.css_shelf()
    lab = dict(zip(names, colors.oklab(palette), strict=True))
    saved = json.loads(dividers.OUT.read_text())
    result = saved["two_choices"]
    # Merge sets instead of traversing the undirected graph used in the study.
    parts = [{name} for name in names]
    for name in names:
        matches = sorted(set(names) - {name}, key=lambda x: math.dist(lab[name], lab[x]))
        assert result["second"][name] == matches[1]
        triple = {name, *matches[:2]}
        parts = [p for p in parts if not p & triple] + [
            set.union(*(p for p in parts if p & triple))
        ]
    assert sorted(map(len, parts)) == [3, 136]
    assert sorted(map(sorted, parts), key=len, reverse=True) == result["components"]
    assert result["components"][1] == ["blueviolet", "darkorchid", "darkviolet"]
    for label, expected in [
        ("shortest", 115),
        ("constrained", 114),
        ("1D SOM", 123),
        ("reordered", 66),
    ]:
        rows = (
            saved["reordered"] if label == "reordered" else saved["fixed_orders"][label]["maximum"]
        )["sections"]
        assert sum(result["second"][v] in row for row in rows for v in row) == expected
        assert result["second_kept"][label] == expected


def test_saved_results_reproduce():
    assert dividers.results() == json.loads(dividers.OUT.read_text())
