"""Maximize books beside their unique nearest color; python -m maps.neighbors.

An edge gets one vote per endpoint that chooses it. Unique nearest neighbors
in a symmetric distance matrix form a forest: a cycle longer than two would
require strictly decreasing distances all the way around it. A shelf keeps a
subset with degree at most two. Conversely, any such subset is disjoint paths
that can be joined into a shelf. Tree dynamic programming optimizes its votes.
"""

import json
from collections import Counter
from functools import cache
from pathlib import Path

import numpy as np

from maps import colors, data

OUT = Path(__file__).parent / "results" / "neighbors.json"


def nearest(distances: np.ndarray) -> list[int]:
    """Require a unique nearest other point for every row."""
    d = distances.copy()
    np.fill_diagonal(d, np.inf)
    order = np.argsort(d, axis=1)
    if np.any(d[np.arange(len(d)), order[:, 0]] == d[np.arange(len(d)), order[:, 1]]):
        raise ValueError("nearest neighbors must be unique")
    return order[:, 0].tolist()


def votes(order: list[int], choices: list[int]) -> int:
    """One point per book whose chosen neighbor is adjacent on the shelf."""
    positions = {v: i for i, v in enumerate(order)}
    return sum(abs(positions[i] - positions[j]) == 1 for i, j in enumerate(choices))


def best_shelf(choices: list[int]) -> tuple[int, list[int]]:
    """Exact maximum and an attaining order for a nearest-neighbor forest."""
    weights = Counter(tuple(sorted((i, j))) for i, j in enumerate(choices))
    graph = [[] for _ in choices]
    for a, b in sorted(weights):
        if a == b:
            raise ValueError("self choices are not allowed")
        graph[a].append(b)
        graph[b].append(a)
    seen = set()
    children = [[] for _ in choices]

    def visit(v: int, parent: int) -> None:
        seen.add(v)
        for u in graph[v]:
            if u == parent:
                continue
            if u in seen:
                raise ValueError("nearest graph must be a forest")
            children[v].append(u)
            visit(u, v)

    roots = []
    for v in range(len(choices)):
        if v not in seen:
            roots.append(v)
            visit(v, -1)

    @cache
    def solve(v: int, parent_kept: bool) -> tuple[int, tuple[tuple[int, int], ...]]:
        baseline = sum(solve(u, False)[0] for u in children[v])
        gains = sorted(
            (
                (weights[tuple(sorted((v, u)))] + solve(u, True)[0] - solve(u, False)[0], u)
                for u in children[v]
            ),
            reverse=True,
        )
        take = {u for gain, u in gains[: 2 - int(parent_kept)] if gain > 0}
        edges = []
        for u in children[v]:
            edges.extend(solve(u, u in take)[1])
            if u in take:
                edges.append((v, u))
        return baseline + sum(g for g, u in gains if u in take), tuple(edges)

    kept = [[] for _ in choices]
    optimum = 0
    for root in roots:
        score, edges = solve(root, False)
        optimum += score
        for a, b in edges:
            kept[a].append(b)
            kept[b].append(a)
    order = []
    used = set()
    for start in range(len(choices)):
        if len(kept[start]) > 1 or start in used:
            continue
        v = start
        while v not in used:
            order.append(v)
            used.add(v)
            remaining = [u for u in kept[v] if u not in used]
            if not remaining:
                break
            v = remaining[0]
    assert len(order) == len(choices) and votes(order, choices) == optimum
    return optimum, order


def lookup(names, distances, orders):
    """The inclusive interval containing every candidate, including the query."""
    radius = distances[names.index("ivory"), names.index("white")]
    result = []
    for factor in (0.5, 1, 2):
        near = distances <= factor * radius
        count = near.sum(axis=1)
        rows = {}
        for name, order in orders.items():
            locations = np.argsort(order)
            spans = [int(np.ptp(locations[row])) + 1 for row in near]
            rows[name] = {
                "contacts": sum(int(near[i, j]) for i, j in zip(order, order[1:], strict=False)),
                "spans": spans,
                "total": sum(spans),
                "ivory_positions": sorted((locations[near[names.index("ivory")]] + 1).tolist()),
            }
        result.append(
            {
                "factor": factor,
                "radius": float(radius * factor),
                "ambiguous": int((count > 1).sum()),
                "pairs": int(np.triu(near, 1).sum()),
                "orders": rows,
            }
        )
    return {"names": names, "thresholds": result}


def results() -> dict:
    """Reproducible CSS orders, comparisons, and a four-hub upper certificate."""
    names, palette = data.css_shelf()
    distances = colors.distances(colors.oklab(palette))
    choices = nearest(distances)
    optimum, order = best_shelf(choices)
    edges = {tuple(sorted((i, j))) for i, j in enumerate(choices)}
    adjacent = [
        [j for j in range(len(names)) if tuple(sorted((i, j))) in edges] for i in range(len(names))
    ]
    hubs = [i for i, neighbors in enumerate(adjacent) if len(neighbors) > 2]
    assert all(tuple(sorted((a, b))) not in edges for a in hubs for b in hubs if a != b)
    forced_losses = sum(len(adjacent[i]) - 2 for i in hubs)
    assert optimum == len(names) - forced_losses
    saved = json.loads((OUT.parent / "maps.json").read_text())["css"]
    constrained = json.loads((OUT.parents[2] / "book/assets/constrained.json").read_text())["nums"]
    orders = {label: row["order"] for label, row in saved.items()} | {
        "constrained": constrained,
        "most nearest neighbors": order,
    }

    def record(shelf: list[int]) -> dict:
        positions = {v: i for i, v in enumerate(shelf)}
        return {
            "score": votes(shelf, choices),
            "order": [names[i] for i in shelf],
            "palette": [palette[i] for i in shelf],
            "lost": [
                names[i] for i, j in enumerate(choices) if abs(positions[i] - positions[j]) != 1
            ],
            "black_midnightblue_separation": abs(
                positions[names.index("black")] - positions[names.index("midnightblue")]
            ),
        }

    # Each walk ends in a mutual choice. Group all walks with the same terminal pair.
    groups = {}
    for i, name in enumerate(names):
        j = i
        while choices[choices[j]] != j:
            j = choices[j]
        key = tuple(sorted((names[j], names[choices[j]])))
        groups.setdefault(key, []).append(name)
    return {
        "colors": len(names),
        "lookup": lookup(names, distances, orders),
        "groups": [
            {"pair": list(pair), "members": members} for pair, members in sorted(groups.items())
        ],
        "metric": "Euclidean Oklab; maps.colors.oklab and maps.colors.distances",
        "objective": "One point per color beside its unique nearest other color, on a linear shelf.",
        "nearest": {names[i]: names[j] for i, j in enumerate(choices)},
        "optimum": optimum,
        "certificate": {
            "hubs": [
                {
                    "name": names[i],
                    "neighbors": [names[j] for j in adjacent[i]],
                    "degree": len(adjacent[i]),
                    "forced_missing_edges": len(adjacent[i]) - 2,
                }
                for i in hubs
            ],
            "pairwise_nonadjacent": True,
            "minimum_lost_votes": forced_losses,
            "upper_bound": len(names) - forced_losses,
            "argument": "A shelf retains at most two edges at each hub. These nonadjacent hubs have disjoint incident-edge sets. Each missing edge loses at least one vote, so their degree-minus-two losses add. The displayed shelf attains the bound.",
        },
        "orders": {label: record(shelf) for label, shelf in orders.items()},
    }


if __name__ == "__main__":
    OUT.write_text(json.dumps(results(), separators=(",", ":")) + "\n")
    print(OUT)
