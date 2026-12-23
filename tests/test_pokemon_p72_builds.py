"""Population invariants using recorded P71 specimens and deterministic edits."""

import json
import random
from copy import deepcopy
from pathlib import Path

from pokemon.p69_analysis import identity
from pokemon.p72_builds import WideRefinement, tournament


def test_tournaments_exclude_first_parent_and_allow_nonelite():
    builds = [{"rank": [i]} for i in range(16)]
    rng = random.Random(72)
    winners = set()
    for _ in range(200):
        draws = []
        a = tournament(rng, builds, list(range(16)), draws=draws)
        b = tournament(rng, builds, list(range(16)), a, draws)
        assert a != b and a not in draws[1]
        assert all(len(set(d)) == 3 for d in draws)
        assert a == max(draws[0]) and b == max(draws[1])
        winners.add(a)
    assert len(winners) > 5


def test_populations_have_unique_arm_budgets_and_reuse_cross_arm_builds():
    source = json.loads(Path("pokemon/results/p71.json").read_text())
    preset = deepcopy(source["rows"][0]["builds"][0])

    class Deterministic(WideRefinement):
        def fresh(self, r, builds, parents, seen):
            b = deepcopy(builds[0])
            for value in range(256):
                b["team"][0]["happiness"] = value
                if identity(b["team"]) not in seen:
                    break
            seen.add(identity(b["team"]))
            b.update(parents=parents, op="test", slot=0, inherited=None)
            return b

    sampler = Deterministic.__new__(Deterministic)
    row: dict = dict(i=0, builds=[preset])
    for stage in range(4):
        ids = sampler.populate(row, stage)
        for i in ids:
            row["builds"][i]["rank"] = [i % 7, 3]
        assert len(ids) == (16 if stage == 0 else 15)
        for pops in row["populations"].values():
            assert len(pops[-1]) == len(set(pops[-1])) == 16
            assert len(set(i for p in pops for i in p)) == 16 + 15 * stage
    assert len(row["builds"]) == 61
    assert len(row["births"]) == 105
    assert all(len(e["tournaments"]) == 2 for e in row["births"] if e["arm"] == "evolved")
