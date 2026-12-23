"""Sixteen-member populations with tournament mating and shared evaluation reuse."""

import random

from pokemon.p69 import ARMS
from pokemon.p69_analysis import identity
from pokemon.p69_builds import BLOCKS, leaders
from pokemon.p71_builds import Refinement


def tournament(rng, builds, population, excluded=None, draws=None):
    eligible = [i for i in population if i != excluded]
    sample = rng.sample(eligible, min(3, len(eligible)))
    if draws is not None:
        draws.append(sample)
    return leaders(builds, sample)[0]


def inheritance(build, builds):
    """Record where parental blocks differ and which survive the final mutation."""
    parents = build["parents"]
    if len(parents) != 2:
        return []
    result = []
    for slot, mon in enumerate(build["team"]):
        for block, fields in enumerate(BLOCKS):
            values = [tuple(builds[p]["team"][slot][f] for f in fields) for p in parents]
            if values[0] != values[1]:
                actual = tuple(mon[f] for f in fields)
                result.append(
                    dict(
                        slot=slot,
                        block=block,
                        source=next(
                            (p for p, v in zip(parents, values, strict=True) if actual == v), None
                        ),
                    )
                )
    return result


class WideRefinement(Refinement):
    width = 16

    def populate(self, row, stage):
        builds = row["builds"]
        first = len(builds)
        index = {identity(b["team"]): i for i, b in enumerate(builds)}
        births = row.setdefault("births", [])

        def append(build, arm, draws=None):
            key = identity(build["team"])
            differences = inheritance(build, builds)
            if key not in index:
                index[key] = len(builds)
                builds.append(dict(build, inherited_differences=differences))
            i = index[key]
            births.append(
                dict(
                    tournaments=draws or [],
                    stage=stage,
                    arm=arm,
                    build=i,
                    parents=build["parents"],
                    slot=build["slot"],
                    op=build["op"],
                    inherited=build["inherited"],
                    inherited_differences=differences,
                )
            )
            return i

        if stage == 0:
            rng = random.Random(f"P72-{row['i']}-shared")
            seen = set(index)
            ids = [
                0,
                *(
                    append(self.fresh(rng, builds, [0], seen), "shared")
                    for _ in range(self.width - 1)
                ),
            ]
            row["populations"] = {arm: [ids.copy()] for arm in ARMS}
        else:
            for arm in ARMS:
                history = row["populations"][arm]
                previous = history[-1]
                seen = {identity(builds[i]["team"]) for pop in history for i in pop}
                rng = random.Random(f"P72-{row['i']}-{stage}-{arm}")
                ids = [leaders(builds, previous)[0]]
                for _ in range(self.width - 1):
                    parents = [0]
                    draws = []
                    if arm == "evolved":
                        a = tournament(rng, builds, previous, draws=draws)
                        parents = [a, tournament(rng, builds, previous, a, draws)]
                    ids.append(append(self.fresh(rng, builds, parents, seen), arm, draws))
                history.append(ids)
        return list(range(0 if stage == 0 else first, len(builds)))
