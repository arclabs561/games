"""Describe build and teammate neighborhoods in three completed P11 seeds."""

import argparse
import hashlib
import json
from collections import Counter, defaultdict
from itertools import product
from math import comb
from pathlib import Path

import numpy as np

from pokemon.overnight import ITEMS, Box
from pokemon.scale_variables import MOVES, WIDTH, domain
from pokemon.stat_goals import STATS

STEPS = 3000


def read_cache(run, coverage):
    manifest = (run / "manifest.json").read_bytes()
    if json.loads(manifest)["config"]["prefix"] != "P11":
        raise ValueError("Expected P11")
    key = hashlib.sha256(manifest).hexdigest()
    data = (coverage / f"builds-v1-{key}.bin").read_bytes()
    if data[:64] != hashlib.sha256(data[64:]).hexdigest().encode():
        raise ValueError("Invalid cache checksum")
    raw = data[64:]
    if len(raw) % (2 * WIDTH) or len(raw) < STEPS * 2 * WIDTH:
        raise ValueError("Three complete seeds required")
    return raw[: STEPS * 2 * WIDTH]


def components(pairs):
    adjacency = defaultdict(set)
    for a, b in pairs:
        adjacency[a].add(b)
        adjacency[b].add(a)
    groups = []
    unseen = set(adjacency)
    while unseen:
        pending = [min(unseen)]
        group = set()
        while pending:
            node = pending.pop()
            if node in group:
                continue
            group.add(node)
            pending.extend(adjacency[node] - group)
        unseen -= group
        groups.append(sorted(group))
    return sorted(groups, key=lambda g: (-len(g), g))


def shells(counts, possibilities, anchor, distance):
    result = [dict(distance=i, seen=0, possible=0, entries=0) for i in range(4)]
    for value in possibilities:
        result[distance(value, anchor)]["possible"] += 1
    for value, n in counts.items():
        row = result[distance(value, anchor)]
        row["seen"] += 1
        row["entries"] += n
    return result


def analyze(raw, box):
    if len(raw) != STEPS * 2 * WIDTH:
        raise ValueError("Exactly three complete seeds required")
    blocks = np.frombuffer(raw, dtype=np.uint8).reshape(STEPS, 2, WIDTH)
    ev_ids, allowed = domain(box)
    n = len(box.names)
    output = {}
    for arm, title in enumerate(("Evolution", "Control")):
        builds = [Counter() for _ in box.names]
        partners = [Counter() for _ in box.names]
        seeds = [defaultdict(set) for _ in box.names]
        teams = blocks[:, arm, : 64 * 13].reshape(STEPS, 64, 13)
        for step, batch in enumerate(teams):
            for t in batch:
                for slot in range(3):
                    i, goal, item, move = map(int, t[slot * 4 : slot * 4 + 4])
                    build = (int(ev_ids[i, goal]), item, move)
                    pair = tuple(sorted(int(t[j * 4]) for j in range(3) if j != slot))
                    builds[i][build] += 1
                    partners[i][pair] += 1
                    seeds[i][pair].add(step // 1000 + 1)
        records = []
        for i, name in enumerate(box.names):
            if not builds[i]:
                records.append(dict(name=name, entries=0))
                continue
            anchor = min(builds[i], key=lambda b: (-builds[i][b], b))
            pair = min(partners[i], key=lambda b: (-partners[i][b], b))
            possibilities = product(
                range(int(ev_ids[i].max()) + 1), range(len(ITEMS)), np.flatnonzero(allowed[i])
            )
            radius = shells(
                builds[i],
                possibilities,
                anchor,
                lambda a, b: sum(x != y for x, y in zip(a, b, strict=True)),
            )
            partner_radius = [
                dict(distance=d, seen=0, possible=p, entries=0)
                for d, p in enumerate((1, 2 * (n - 3), comb(n - 3, 2)))
            ]
            for p, count in partners[i].items():
                row = partner_radius[2 - len(set(p) & set(pair))]
                row["seen"] += 1
                row["entries"] += count
            goal = next(g for g, v in enumerate(ev_ids[i]) if v == anchor[0])
            mon = box.materialize((name, goal, ITEMS[anchor[1]], MOVES[anchor[2]]))[0]
            recurrent = [p for p, support in seeds[i].items() if len(support) >= 2]
            records.append(
                dict(
                    name=name,
                    entries=sum(builds[i].values()),
                    anchor_build=dict(
                        evs={s: mon["evs"][s] for s in STATS},
                        item=ITEMS[anchor[1]] or "No item",
                        move=MOVES[anchor[2]] or "Stock",
                    ),
                    anchor_partners=[box.names[j] for j in pair],
                    build_shells=radius,
                    partner_shells=partner_radius,
                    pairs=[
                        dict(
                            partners=[box.names[j] for j in p],
                            entries=partners[i][p],
                            seeds=sorted(seeds[i][p]),
                        )
                        for p in sorted(
                            recurrent, key=lambda p: (-len(seeds[i][p]), -partners[i][p], p)
                        )[:20]
                    ],
                    recurrent_pairs=len(recurrent),
                    clusters=[[box.names[j] for j in group] for group in components(recurrent)],
                )
            )
        output[title] = records
    return dict(
        steps=STEPS,
        seeds=3,
        arms=output,
        caveats=[
            "Distances count changed categorical fields, without weighting their battle effects.",
            "Anchors are the most frequently entered build and partner pair, with deterministic lexical ties.",
            "Entries include returning parents. Counts describe sampling effort, not independent evidence.",
            "Clusters connect partner pairs seen in at least two seeds, conditional on the focal species.",
            "Connected components can chain dissimilar pairs. Recurrence does not establish synergy or interchangeable function.",
            "Possible partner pairs ignore item and move assignments. Build shells use the restricted specimen catalog.",
        ],
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("run", "coverage", "root", "out"):
        p.add_argument("--" + key, type=Path, required=True)
    args = p.parse_args()
    data = analyze(read_cache(args.run, args.coverage), Box(args.root, True))
    args.out.write_text(json.dumps(data, indent=2) + "\n")
    print({a: len(v) for a, v in data["arms"].items()})
