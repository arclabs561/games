"""Bounded seeded annealing of intact nearest-match groups on six shelves."""

import json
import math
import random
from pathlib import Path

from maps import colors
from maps.dividers import kept, pack_groups

OUT = Path(__file__).parent / "results" / "repack.json"
STEPS = 120000
SEEDS = tuple(range(10))


def inputs():
    source = json.loads((OUT.parent / "neighbors.json").read_text())
    groups = [row["members"] for row in source["groups"]]
    ref = source["orders"]["shortest"]
    names = ref["order"]
    lab = colors.oklab(ref["palette"])
    distances = colors.distances(lab)
    requests = {
        name: [
            names[j]
            for j in sorted((j for j in range(len(names)) if j != i), key=distances[i].__getitem__)[
                :5
            ]
        ]
        for i, name in enumerate(names)
    }
    return source, groups, names, lab, requests


def optimize(groups, requests, objective, seed, steps=STEPS):
    """Anneal single-group transfers and two-group swaps; reject capacity violations."""
    rng = random.Random(seed)
    owner = {name: i for i, group in enumerate(groups) for name in group}
    weights = {}
    for name, targets in requests.items():
        for target in targets[1:2] if objective == "second" else targets:
            a, b = sorted((owner[name], owner[target]))
            if a != b:
                weights[a, b] = weights.get((a, b), 0) + 1
    edges = [[] for _ in groups]
    for (a, b), weight in weights.items():
        edges[a].append((b, weight))
        edges[b].append((a, weight))
    packed = pack_groups(groups, (23, 23, 23, 23, 23, 24))
    state = [0] * len(groups)
    for shelf, indices in enumerate(packed):
        for i in indices:
            state[i] = shelf
    sizes = [len(group) for group in groups]
    loads = [sum(sizes[i] for i in indices) for indices in packed]
    score = sum(w for (a, b), w in weights.items() if state[a] == state[b])
    best, best_score = state[:], score
    for step in range(steps):
        a = rng.randrange(len(groups))
        b = rng.randrange(len(groups) + 1)
        old_a = state[a]
        old_b = state[b] if b < len(groups) else rng.randrange(6)
        if old_a == old_b:
            continue
        size_b = sizes[b] if b < len(groups) else 0
        change = sizes[a] - size_b
        if not (0 < loads[old_a] - change <= 24 and 0 < loads[old_b] + change <= 24):
            continue
        delta = sum(w * ((old_b == state[j]) - (old_a == state[j])) for j, w in edges[a] if j != b)
        if b < len(groups):
            delta += sum(
                w * ((old_a == state[j]) - (old_b == state[j])) for j, w in edges[b] if j != a
            )
        # Four reheats spend equal effort exploring and cooling in every run.
        phase = (step % (steps // 4)) / (steps // 4)
        temperature = (2.0 if objective == "second" else 5.0) * (0.02**phase)
        if delta >= 0 or rng.random() < math.exp(delta / temperature):
            state[a] = old_b
            if b < len(groups):
                state[b] = old_a
            loads[old_a] -= change
            loads[old_b] += change
            score += delta
            if score > best_score:
                best, best_score = state[:], score
    return best


def witness(state, source, groups, names, lab, requests):
    lightness = dict(zip(names, lab[:, 0], strict=True))
    sections = [
        sorted(
            [name for i, group in enumerate(groups) if state[i] == shelf for name in group],
            key=lambda name: (lightness[name], name),
        )
        for shelf in range(6)
    ]
    location = {name: i for i, section in enumerate(sections) for name in section}
    return {
        "first_kept": kept(sections, source["nearest"]),
        "second_kept": sum(
            location[name] == location[targets[1]] for name, targets in requests.items()
        ),
        "top_five_kept": sum(
            location[name] == location[target]
            for name, targets in requests.items()
            for target in targets
        ),
        "sizes": list(map(len, sections)),
        "sections": sections,
    }


def results():
    source, groups, names, lab, requests = inputs()
    losses = {}
    for objective, metric in (("second", "second_kept"), ("top_five", "top_five_kept")):
        runs = [
            {
                "seed": seed,
                **witness(
                    optimize(groups, requests, objective, seed),
                    source,
                    groups,
                    names,
                    lab,
                    requests,
                ),
            }
            for seed in SEEDS
        ]
        losses[objective] = {
            "range": [min(row[metric] for row in runs), max(row[metric] for row in runs)],
            "best": max(runs, key=lambda row: row[metric]),
            "runs": runs,
        }
    return {
        "method": "Seeded simulated annealing; single-group transfers and two-group swaps; four geometric cooling cycles; same initial packing and seeds for both objectives.",
        "steps_per_seed": STEPS,
        "seeds": list(SEEDS),
        "books": len(names),
        "groups": len(groups),
        "capacity": 24,
        "shelves": 6,
        "top_five_requests": 5 * len(names),
        "losses": losses,
    }


if __name__ == "__main__":
    OUT.write_text(json.dumps(results(), indent=2) + "\n")
    print(OUT)
