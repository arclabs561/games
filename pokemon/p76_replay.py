"""Replay all P76 parent selection, mutations, legality checks and trainer draws."""

import argparse
import subprocess
from pathlib import Path

from pokemon.emerald_probe import schedule
from pokemon.emerald_streak import Streak
from pokemon.frontier_setup import verified_inputs
from pokemon.overnight import HERE, Box
from pokemon.p53_report import read
from pokemon.p55 import digest
from pokemon.p74_builds import OpenRefinement
from pokemon.p76 import advance, founders
from pokemon.p76_pool import prepare
from pokemon.scale_audit import verify


def replay(deps, folder):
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
        sampler = OpenRefinement(root, validator, Box(root).names)
        sampler.presets = prepare(sampler, root)
        pairs: list[list[dict]] = []
        for seed, group in enumerate(raw["rows"]):
            initial = founders(sampler, seed)
            pairs.append(
                [dict(seed=seed, arm=r["arm"], candidates=initial.copy(), rounds=[]) for r in group]
            )
        for g in range(6):
            for pair, expected in zip(pairs, raw["rows"], strict=True):
                for row, r in zip(pair, expected, strict=True):
                    ids = advance(row, sampler) if g else list(range(64))
                    verify(ids == r["rounds"][g]["ids"], "Population replay")
                    row["rounds"].append(r["rounds"][g])
        for pair, expected in zip(pairs, raw["rows"], strict=True):
            for row, r in zip(pair, expected, strict=True):
                verify(row["candidates"] == r["candidates"], "Mutation or inheritance drift")
        verify(dict(sampler.rejected) == raw["rejected"], "Rejection drift")

    for stage in raw["counts"]:
        n = 24 if stage == "test" else 6 if stage == "select" else 2
        for seed in range(len(raw["rows"])):
            prefix = "P76-test" if stage == "test" else f"P76-{seed}-{stage}"
            expected = [schedule(tower, f"{prefix}-{i}", 70, True) for i in range(n)]
            verify(read(folder / f"{stage}-{seed}.json") == expected, "Trainer replay")
    return sum(len(r["candidates"]) for group in pairs for r in group)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("folder", type=Path)
    cli.add_argument("--deps", required=True, type=Path)
    args = cli.parse_args()
    print(replay(args.deps, args.folder))
