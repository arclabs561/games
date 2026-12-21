"""Budgeted trio islands and exact recombination for independent Dome entries.

Scores must use fixed opponents and seeds per slot. The two entries share only
a species-disjointness constraint. Resources, linked battles or adaptive opposing
policies invalidate additivity. The CLI reads selection records only.
"""

import argparse
import json
import random
from itertools import permutations
from pathlib import Path


def join(islands):
    """Return every maximizing disjoint ordered pair and the feasible pair count."""
    best = -1
    winners = []
    feasible = 0
    for a, av in islands[0].items():
        for b, bv in islands[1].items():
            if set(a).isdisjoint(b):
                feasible += 1
                value = sum(av) + sum(bv)
                if value > best:
                    best, winners = value, []
                if value == best:
                    winners.append((a, b))
    return {"wins": best if winners else None, "ties": winners, "feasible": feasible}


def recorded(data):
    """Audit duplicate halves and combine only previously scored training halves."""
    islands = [{}, {}]
    sources = [{}, {}]
    n = len(data["train"])
    for row, batch in zip(
        data["candidates"], data["records"][: len(data["candidates"])], strict=True
    ):
        if len(batch) != 2 * n:
            raise ValueError("Incomplete selection batch")
        for slot in range(2):
            trio = tuple(row["team"][3 * slot : 3 * slot + 3])
            wins = tuple(b["win"] for b in batch[n * slot : n * (slot + 1)])
            if trio in islands[slot] and islands[slot][trio] != wins:
                raise ValueError("Same trio has inconsistent outcomes")
            islands[slot][trio] = wins
            sources[slot].setdefault(trio, []).append(row["id"])
    result = join(islands)
    result["sources"] = [
        [sources[s][trio] for s, trio in enumerate(pair)] for pair in result["ties"]
    ]
    result["unique_halves"] = [len(x) for x in islands]
    result["new_battles"] = 0
    return result


def search(species, score, budget=56, seed=0, method="islands"):
    """Spend exactly budget new trio evaluations, alternating two entry slots.

    Keep one champion for every unordered trio as a diversity archive. Crossover
    combines two archived ordered trios. Mutation replaces one or two species.
    Every fourth proposal explores uniformly. Exact joining chooses complementary
    disjoint partners from all evaluated trios after each pair of evaluations.
    Random search uses the same callback calls and per-slot battle count.
    """
    species = tuple(species)
    if len(species) < 6 or len(set(species)) != len(species):
        raise ValueError("Need six distinct species")
    if budget < 2 or budget > 2 * len(species) * (len(species) - 1) * (len(species) - 2):
        raise ValueError("Budget outside available ordered triples")
    if method not in ("islands", "random"):
        raise ValueError("Unknown method")
    rng = random.Random(seed)
    islands = [{}, {}]
    history = []
    width = None
    for step in range(budget):
        slot = step % 2
        bank = islands[slot]
        proposal = None
        if method == "islands" and len(bank) >= 2 and step % 8 not in (0, 1):
            # Preserve distinct species combinations before selecting parents.
            archive = {}
            for trio, wins in bank.items():
                key = frozenset(trio)
                if key not in archive or sum(wins) > sum(bank[archive[key]]):
                    archive[key] = trio
            parents = list(archive.values())

            def tournament(parents=parents, bank=bank):
                sample = rng.sample(parents, min(3, len(parents)))
                return max(sample, key=lambda candidate: sum(bank[candidate]))

            first, second = tournament(), tournament()
            child = list(first[: rng.randint(1, 2)])
            child += [n for n in second + first if n not in child][: 3 - len(child)]
            for pos in rng.sample(range(3), rng.choice((1, 1, 2))):
                child[pos] = rng.choice([n for n in species if n not in child])
            proposal = tuple(child)
        if proposal is None or proposal in bank:
            for _ in range(100):
                proposal = tuple(rng.sample(species, 3))
                if proposal not in bank:
                    break
            else:
                proposal = next(t for t in permutations(species, 3) if t not in bank)
        wins = tuple(score(slot, proposal))
        if not wins or any(w not in (0, 1) for w in wins):
            raise ValueError("Scores must be nonempty binary win vectors")
        if width is None:
            width = len(wins)
        if len(wins) != width:
            raise ValueError("Evaluation budgets differ across trios")
        bank[proposal] = wins
        if step % 2:
            result = join(islands)
            history.append({"evaluations": step + 1, "wins": result["wins"]})
    assert width is not None
    return {
        "method": method,
        "evaluations": budget,
        "battles": budget * width,
        "history": history,
        "best": join(islands),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    args = parser.parse_args()
    print(json.dumps(recorded(json.loads(args.input.read_text())), indent=2))
