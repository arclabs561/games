"""Independent shelf counts and the four-hub certificate."""

import json
from itertools import permutations

import numpy as np
import pytest

from maps import colors, data, neighbors


@pytest.mark.parametrize(
    "choices",
    [[1, 0], [1, 0, 1], [1, 0, 0, 0], [1, 0, 0, 0, 1, 1], [1, 0, 3, 2, 3, 4]],
)
def test_forest_optimizer_against_every_shelf(choices):
    def count(order):
        return sum(
            choices[a] == b or choices[b] == a for a, b in zip(order, order[1:], strict=False)
        ) + sum(choices[a] == b and choices[b] == a for a, b in zip(order, order[1:], strict=False))

    expected = max(count(order) for order in permutations(range(len(choices))))
    actual, order = neighbors.best_shelf(choices)
    assert actual == expected == count(order)
    assert sorted(order) == list(range(len(choices)))


def test_reject_cycle_and_tie():
    with pytest.raises(ValueError, match="forest"):
        neighbors.best_shelf([1, 2, 0])
    with pytest.raises(ValueError, match="unique"):
        neighbors.nearest(np.ones((3, 3)) - np.eye(3))


def test_css_certificate_without_using_optimizer_or_vote_counter():
    saved = json.loads(neighbors.OUT.read_text())
    names, palette = data.css_shelf()
    lab = colors.oklab(palette)
    # Recompute each nearest directly from coordinates, not colors.distances.
    nearest = {}
    for i, name in enumerate(names):
        ranked = sorted(
            (sum((float(a) - float(b)) ** 2 for a, b in zip(lab[i], lab[j], strict=True)), other)
            for j, other in enumerate(names)
            if i != j
        )
        assert ranked[0][0] < ranked[1][0]
        nearest[name] = ranked[0][1]
    assert nearest == saved["nearest"]
    assert len(nearest) == saved["colors"] == 139
    edges = {frozenset((name, other)) for name, other in nearest.items()}
    cert = saved["certificate"]
    hubs = {row["name"] for row in cert["hubs"]}
    assert hubs == {"mediumturquoise", "midnightblue", "orange", "slategray"}
    assert all(len(edge & hubs) <= 1 for edge in edges)
    forced = 0
    for row in cert["hubs"]:
        incident = {next(iter(edge - {row["name"]})) for edge in edges if row["name"] in edge}
        assert set(row["neighbors"]) == incident
        assert row["degree"] == len(incident)
        assert row["forced_missing_edges"] == len(incident) - 2
        forced += len(incident) - 2
    assert forced == cert["minimum_lost_votes"] == 5
    assert saved["optimum"] == cert["upper_bound"] == 139 - forced
    for row in saved["orders"].values():
        order = row["order"]
        assert sorted(order) == names
        assert row["palette"] == [palette[names.index(n)] for n in order]
        pairs = {frozenset((a, b)) for a, b in zip(order, order[1:], strict=False)}
        lost = [n for n in names if frozenset((n, nearest[n])) not in pairs]
        assert row["score"] == len(names) - len(lost)
        assert row["lost"] == lost
    assert saved["orders"]["most nearest neighbors"]["score"] == 134
    assert saved["orders"]["shortest"]["score"] == 122
    assert saved["orders"]["1D SOM"]["score"] == 102
    assert saved["orders"]["constrained"]["score"] == 121
    assert saved["orders"]["shortest"]["black_midnightblue_separation"] == 134


def test_saved_results_reproduce():
    assert neighbors.results() == json.loads(neighbors.OUT.read_text())


def test_same_section_and_single_linkage_have_different_limits():
    saved = json.loads(neighbors.OUT.read_text())
    names, hexes = data.css_shelf()
    groups = saved["groups"]
    assert len(groups) == 42 and sorted(n for g in groups for n in g["members"]) == names
    links = saved["nearest"]
    assert {tuple(g["pair"]) for g in groups} == {
        (a, b) for a, b in links.items() if a < b and links[b] == a
    }
    for g in groups:
        assert set(g["pair"]).issubset(g["members"])
        assert all(links[n] in g["members"] for n in g["members"])
    black = next(g for g in groups if "black" in g["members"])
    assert black == dict(
        pair=["darkblue", "navy"], members=["black", "darkblue", "indigo", "midnightblue", "navy"]
    )
    assert links["black"] == links["indigo"] == "midnightblue" and links["midnightblue"] == "navy"
    d = colors.distances(colors.oklab(hexes))
    order = [names.index(n) for n in saved["orders"]["constrained"]["order"]]
    b = names.index("black")
    minimum = min(d[b, i] for i in range(len(names)) if i != b)
    assert max(d[a, b] for a, b in zip(order, order[1:], strict=False)) == minimum


def test_candidates_and_contacts_by_direct_pair_enumeration():
    from math import dist

    saved = json.loads(neighbors.OUT.read_text())
    names, palette = data.css_shelf()
    points = dict(zip(names, colors.oklab(palette), strict=True))
    lookup = saved["lookup"]
    assert lookup["names"] == names
    assert [row["ambiguous"] for row in lookup["thresholds"]] == [6, 29, 70]
    for row in lookup["thresholds"]:
        radius = row["factor"] * dist(points["ivory"], points["white"])
        matches = {a: {b for b in names if dist(points[a], points[b]) <= radius} for a in names}
        assert sum(len(opts) - 1 for opts in matches.values()) == 2 * row["pairs"]
        for label, record in row["orders"].items():
            shelf = saved["orders"][label]["order"]
            ids = {a: [i + 1 for i, b in enumerate(shelf) if b in matches[a]] for a in names}
            expected = [ids[a][-1] - ids[a][0] + 1 for a in names]
            assert record["spans"] == expected
            assert record["total"] == sum(expected)
            assert record["ivory_positions"] == ids["ivory"]
            assert record["contacts"] == sum(shelf[i + 1] in matches[shelf[i]] for i in range(138))
