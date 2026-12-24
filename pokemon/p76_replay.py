"""Replay P76, P77 or P79 parent selection, mutations, legality checks and trainer draws."""

import argparse
import subprocess
from pathlib import Path

from pokemon.emerald_probe import schedule
from pokemon.emerald_streak import Streak
from pokemon.frontier_setup import verified_inputs
from pokemon.overnight import HERE, Box, dump
from pokemon.p53_report import read
from pokemon.p55 import digest
from pokemon.p76_pool import prepare
from pokemon.scale_audit import verify


def replay(deps, folder, *, study="P76"):
    rounds, cases = (4, 4) if study == "P79" else (6, 2)
    if study == "P79":
        from pokemon.p79 import WIDTH, advance, founders
        from pokemon.p79 import OpenRefinement as TrialSampler
    elif study == "P77":
        from pokemon.p77 import WIDTH, advance, founders
        from pokemon.p77 import AdaptiveRefinement as TrialSampler
    elif study == "P76":
        from pokemon.p76 import WIDTH, advance, founders
        from pokemon.p76 import OpenRefinement as TrialSampler
    else:
        raise ValueError("Unknown study")
    raw = read(folder / "raw.json")
    root, sim, engine = verified_inputs(deps)
    verify(raw["compiled"] == engine, "Engine drift")
    verify(all(digest(HERE / f) == h for f, h in raw["files"].items()), "Source drift")
    tower = Streak(root)
    with subprocess.Popen(
        ["node", str(HERE / "p18_validate.js"), str(sim), str(root)],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        text=True,
    ) as validator:
        sampler = TrialSampler(root, validator, Box(root).names)
        sampler.presets = prepare(sampler, root)
        pairs: list[list[dict]] = []
        for seed, group in enumerate(raw["rows"]):
            initial = founders(sampler, seed)
            pairs.append(
                [dict(seed=seed, arm=r["arm"], candidates=initial.copy(), rounds=[]) for r in group]
            )
        for g in range(rounds):
            for pair, expected in zip(pairs, raw["rows"], strict=True):
                for row, r in zip(pair, expected, strict=True):
                    ids = advance(row, sampler) if g else list(range(WIDTH))
                    verify(ids == r["rounds"][g]["ids"], "Population replay")
                    row["rounds"].append(r["rounds"][g])
        for pair, expected in zip(pairs, raw["rows"], strict=True):
            for row, r in zip(pair, expected, strict=True):
                verify(
                    dump(row["candidates"]) == dump(r["candidates"]),
                    "Mutation or inheritance drift",
                )
        verify(dict(sampler.rejected) == raw["rejected"], "Rejection drift")

    for stage in raw["counts"]:
        n = 24 if stage == "test" else 6 if stage == "select" else cases
        for seed in range(len(raw["rows"])):
            prefix = f"{study}-test" if stage == "test" else f"{study}-{seed}-{stage}"
            expected = [schedule(tower, f"{prefix}-{i}", 70, True) for i in range(n)]
            verify(read(folder / f"{stage}-{seed}.json") == expected, "Trainer replay")
    return sum(len(r["candidates"]) for group in pairs for r in group)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("folder", type=Path)
    cli.add_argument("--deps", required=True, type=Path)
    cli.add_argument("--study", choices=("P76", "P77", "P79"), default="P76")
    args = cli.parse_args()
    print(replay(args.deps, args.folder, study=args.study))
