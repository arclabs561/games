"""Exact second-choice optimum while preserving every first choice.

Any shelf assignment cuts a subset of the listed forest edges. Its uncut
components each fit in one shelf. The dynamic program lists every such cut
with weight at most eleven: a better-than-127 assignment must occur here,
since only eleven of the 139 directed choices could be lost. For each cut,
exhaustive bin assignment keeps uncut components together, separates endpoints
of cut forest edges, and charges ALL cross-shelf second choices. Components
may share a shelf unless a cut forest edge forbids it. Empty-bin symmetry is
the only symmetry reduction. No feasible assignment survives; the saved
packing attains 127. This proves optimality under the intact-group condition.
"""

import json
from collections import Counter, defaultdict
from pathlib import Path

OUT = Path(__file__).with_name("results") / "packing-bound.json"
# A spanning forest of the second-choice graph, indexed by neighbors.json groups.
FOREST = [
    (6, 40, 4),
    (28, 30, 3),
    (11, 18, 2),
    (4, 21, 2),
    (32, 38, 2),
    (4, 34, 2),
    (20, 36, 3),
    (2, 41, 2),
    (32, 39, 3),
    (25, 33, 3),
    (3, 22, 3),
    (6, 17, 2),
    (0, 41, 2),
    (26, 30, 2),
    (15, 18, 3),
    (9, 34, 2),
    (24, 27, 3),
    (14, 27, 1),
    (24, 37, 3),
    (0, 35, 1),
    (19, 28, 1),
    (12, 20, 2),
    (21, 23, 2),
    (10, 29, 1),
    (8, 31, 1),
    (7, 27, 2),
    (5, 11, 1),
    (13, 24, 1),
    (24, 38, 2),
    (30, 38, 2),
    (20, 29, 2),
    (7, 31, 1),
    (5, 39, 1),
    (1, 19, 1),
    (6, 37, 1),
    (3, 35, 1),
    (1, 25, 1),
    (10, 39, 1),
    (9, 33, 1),
    (4, 35, 1),
]


def forest_cuts(sizes, forest, capacity, budget):
    """Enumerate every cut mask whose retained components fit the capacity."""
    adj = [[] for _ in sizes]
    for i, (a, b, w) in enumerate(forest):
        adj[a].append((b, w, i))
        adj[b].append((a, w, i))
    seen = set()

    def visit(v, parent):
        seen.add(v)
        out = {(sizes[v], 0): [0]}
        for u, w, i in adj[v]:
            if u == parent:
                continue
            if u in seen:
                raise ValueError("certificate is not a forest")
            child = visit(u, v)
            nxt = defaultdict(list)
            for (s, c), masks in out.items():
                for (t, d), others in child.items():
                    if c + d + w <= budget:
                        nxt[s, c + d + w].extend(a | b | (1 << i) for a in masks for b in others)
                    if s + t <= capacity and c + d <= budget:
                        nxt[s + t, c + d].extend(a | b for a in masks for b in others)
            out = nxt
        return out

    combined = {0: [0]}
    for v in range(len(sizes)):
        if v in seen:
            continue
        tree = visit(v, -1)
        nxt = defaultdict(list)
        for c, masks in combined.items():
            for (_, d), others in tree.items():
                if c + d <= budget:
                    nxt[c + d].extend(a | b for a in masks for b in others)
        combined = nxt
    return combined


def pack_cut(sizes, forest, edges, mask, capacity, shelves, budget):
    """Return a packing realizing this forest cut within the total loss budget."""
    parent = list(range(len(sizes)))

    def root(v):
        while parent[v] != v:
            v = parent[v]
        return v

    for i, (a, b, _) in enumerate(forest):
        if not mask & (1 << i):
            parent[root(a)] = root(b)
    groups = defaultdict(list)
    for v in range(len(sizes)):
        groups[root(v)].append(v)
    components = sorted(groups.values(), key=lambda vs: -sum(sizes[v] for v in vs))
    owner = {v: i for i, vs in enumerate(components) for v in vs}
    masses = [sum(sizes[v] for v in vs) for vs in components]
    forbidden = {
        tuple(sorted((owner[a], owner[b]))) for i, (a, b, _) in enumerate(forest) if mask & (1 << i)
    }
    weights = Counter()
    for (a, b), w in edges.items():
        if owner[a] != owner[b]:
            weights[tuple(sorted((owner[a], owner[b])))] += w
    assignment = []
    loads = [0] * shelves

    def search(i, loss):
        if i == len(components):
            return [
                [v for j, vs in enumerate(components) if assignment[j] == b for v in vs]
                for b in range(shelves)
            ]
        for b in range(shelves):
            if loads[b] + masses[i] > capacity:
                continue
            if any(assignment[j] == b and (j, i) in forbidden for j in range(i)):
                continue
            extra = sum(weights[j, i] for j in range(i) if assignment[j] != b)
            if loss + extra > budget:
                continue
            was_empty = loads[b] == 0
            loads[b] += masses[i]
            assignment.append(b)
            found = search(i + 1, loss + extra)
            assignment.pop()
            loads[b] -= masses[i]
            if found is not None:
                return found
            if was_empty:
                break
        return None

    return search(0, 0)


def results():
    neighbors = json.loads((OUT.parent / "neighbors.json").read_text())
    dividers = json.loads((OUT.parent / "dividers.json").read_text())
    groups = [g["members"] for g in neighbors["groups"]]
    sizes = [len(g) for g in groups]
    owner = {v: i for i, g in enumerate(groups) for v in g}
    seconds = dividers["two_choices"]["second"]
    edges = Counter(
        tuple(sorted((owner[a], owner[b]))) for a, b in seconds.items() if owner[a] != owner[b]
    )
    assert all(edges[a, b] == w for a, b, w in FOREST)
    budget = 11
    cuts = forest_cuts(sizes, FOREST, 24, budget)
    witness = None
    examined = 0
    for _loss, masks in sorted(cuts.items()):
        for mask in masks:
            examined += 1
            witness = pack_cut(sizes, FOREST, edges, mask, 24, 6, budget)
            if witness is not None:
                break
        if witness is not None:
            break
    if witness is not None:
        raise ValueError("a packing exceeds the claimed optimum")
    return {
        "capacity": 24,
        "shelves": 6,
        "loss_budget": budget,
        "forest": [list(edge) for edge in FOREST],
        "forest_cut_counts": {str(k): len(v) for k, v in sorted(cuts.items())},
        "examined": examined,
        "packing_above_127": witness,
        "second_choice_upper_bound": 127,
        "attaining_packing": [
            [7, 13, 24, 27, 37],
            [4, 9, 21, 23, 34],
            [5, 10, 26, 28, 30, 32, 38, 39, 14],
            [0, 2, 3, 22, 35, 41, 16],
            [12, 20, 29, 36, 11, 15, 18],
            [1, 19, 25, 33, 6, 17, 40, 8, 31],
        ],
    }


if __name__ == "__main__":
    result = results()
    OUT.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({k: v for k, v in result.items() if k != "forest"}))
