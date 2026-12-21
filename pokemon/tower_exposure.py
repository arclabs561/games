"""Enumerate ordinary Emerald Tower exposure under independent uniform RNG words."""

import argparse
import json
import math
from collections import Counter
from pathlib import Path


def exposure(sets, tickets, predicate, high_tier=849):
    """Probability of at least one matching member among three accepted draws.

    Rejections retain the original ticket weights. RNG words are independent
    uniform 16-bit values here, without cartridge PRNG or personality coupling.
    """
    if not tickets or len(tickets) > 65536:
        raise ValueError("Expected 1 to 65536 tickets")
    q, r = divmod(65536, len(tickets))
    weights = Counter()
    for i, key in enumerate(tickets):
        if key <= high_tier:
            weights[key] += q + (i < r)
    keys = list(weights)
    if not keys:
        raise ValueError("No eligible templates")
    total = sum(weights.values())
    hit = {k: bool(predicate(sets[k])) for k in keys}
    tables = []
    for matching in (False, True):
        species, items, joint = Counter(), Counter(), Counter()
        mass = 0
        for k, w in weights.items():
            if matching and not hit[k]:
                continue
            s, item = sets[k]["species"], sets[k]["item"]
            mass += w
            species[s] += w
            if item != "NONE":
                items[item] += w
                joint[s, item] += w
        tables.append((mass, species, items, joint))

    def remaining(table, a, b=None):
        mass, species, items, joint = table
        selected = (a,) if b is None else (a, b)
        sp = {sets[k]["species"] for k in selected}
        it = {sets[k]["item"] for k in selected} - {"NONE"}
        return (
            mass
            - sum(species[s] for s in sp)
            - sum(items[i] for i in it)
            + sum(joint[s, i] for s in sp for i in it)
        )

    contributions = []
    for a in keys:
        wa = weights[a]
        available = remaining(tables[0], a)
        if not available:
            raise ValueError("No second member")
        for b in keys:
            if sets[a]["species"] == sets[b]["species"] or (
                sets[a]["item"] != "NONE" and sets[a]["item"] == sets[b]["item"]
            ):
                continue
            third = remaining(tables[0], a, b)
            if not third:
                raise ValueError("No third member")
            p = wa / total * weights[b] / available
            fraction = 1 if hit[a] or hit[b] else remaining(tables[1], a, b) / third
            contributions.append(p * fraction)
    return math.fsum(contributions)


def report(sets, trainers, species):
    if set(trainers) != set(range(300)):
        raise ValueError("Expected all 300 ordinary trainers")
    # Identical ordered lists have identical modulo weights.
    cache = {}
    rows = {}
    for trainer, tickets in trainers.items():
        key = tuple(tickets)
        if key not in cache:
            cache[key] = exposure(sets, tickets, lambda m: m["species"] == species)
        rows[trainer] = cache[key]
    return dict(
        species=species,
        per_trainer=rows,
        all_300_mean=math.fsum(rows.values()) / 300,
        late_200_299_mean=math.fsum(rows[i] for i in range(200, 300)) / 100,
        unique_ticket_lists=len(cache),
        assumptions="Independent uniform 16-bit RNG words; first ordinary trainer in a challenge; level 50; excludes special trainers and Frontier Brain.",
    )


if __name__ == "__main__":
    from pokemon.tower_catalog import catalog

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--species", default="LATIOS")
    args = parser.parse_args()
    result = report(*catalog(args.root), args.species.upper())
    with args.out.open("x") as f:
        json.dump(result, f, indent=2)
        f.write("\n")
    print({k: v for k, v in result.items() if k != "per_trainer"})
