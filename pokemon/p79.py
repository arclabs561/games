"""Compare mean tournament selection with automatic epsilon lexicase on four lists."""

import argparse
import random
from pathlib import Path

from pokemon.p69_analysis import identity
from pokemon.p74 import best
from pokemon.p74_builds import NoCrossError, OpenRefinement
from pokemon.p75 import ITEMS
from pokemon.p79_selection import choose
from pokemon.tower_evolution import run_trial

ARMS = ("mean", "cases")
SEEDS = 28
WIDTH = 12


def founders(sampler, seed):
    rng = random.Random(f"P79-founders-{seed}")
    seen = set()
    result = []
    names = sorted(sampler.presets)
    for _ in range(10000):
        trio = rng.sample(names, 3)
        key = tuple(sorted(trio))
        if key in seen:
            continue
        team = [
            dict(sampler.presets[n], item=item)
            for n, item in zip(trio, rng.sample(ITEMS, 3), strict=True)
        ]
        if not sampler.accepted(team):
            continue
        seen.add(key)
        result.append(
            dict(
                team=team,
                stats=sampler.stats(team),
                states=[None] * 3,
                program=None,
                parents=[],
                op="founder",
                slot=None,
            )
        )
        if len(result) == WIDTH:
            return result
    raise ValueError("Founder budget")


def advance(row, sampler):
    last = row["rounds"][-1]
    builds = row["candidates"]
    seen = {identity(b["team"]) for b in builds}
    ids = sorted(last["ids"], key=lambda i: (-sum(last["scores"][str(i)]), i))[:2]
    for j in range(2, WIDTH):
        tag = f"P79-{row['seed']}-{len(row['rounds'])}-{j}"
        parents = random.Random(tag + "-parents")
        edits = random.Random(tag + "-edits")
        order_rng = random.Random(tag + "-order")
        for retry in range(32):
            orders = [order_rng.sample(range(4), 4) for _ in range(2)]
            draws = [parents.sample(last["ids"], 3)]
            a = (
                best(draws[0], last["scores"])
                if row["arm"] == "mean"
                else choose(draws[0], last["scores"], orders[0])
            )
            draws.append(parents.sample([i for i in last["ids"] if i != a], 3))
            b = (
                best(draws[1], last["scores"])
                if row["arm"] == "mean"
                else choose(draws[1], last["scores"], orders[1])
            )
            try:
                child = sampler.child(edits, builds[a], builds[b], seen, open_species=True)
                child.update(
                    parents=[a, b], draws=draws, orders=orders, retries=retry, program=None
                )
                break
            except NoCrossError:
                sampler.rejected["pair"] += 1
        else:
            raise NoCrossError("Pair limit")
        ids.append(len(builds))
        builds.append(child)
    return ids


def run(deps, out):
    run_trial(
        deps,
        out,
        label_prefix="P79",
        seeds=SEEDS,
        arms=ARMS,
        width=WIDTH,
        rounds=4,
        cases=4,
        workers_count=6,
        timeout=1800,
        sources=("p79.py", "p79_selection.py"),
        sampler_type=OpenRefinement,
        founders=founders,
        advance=advance,
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--deps", required=True, type=Path)
    cli.add_argument("--out", required=True, type=Path)
    args = cli.parse_args()
    run(args.deps, args.out)
