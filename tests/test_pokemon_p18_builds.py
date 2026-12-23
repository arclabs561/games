import copy
import random
from pathlib import Path

import pytest

from pokemon.p18_builds import Builds

SIM = Path("/tmp/p3-dome/pokemon-showdown/dist/sim")


@pytest.mark.skipif(not SIM.exists(), reason="Pinned simulator required")
def test_builds_reject_conflicts_and_validate_mutations():
    rng = random.Random(172)
    with Builds(SIM, 100) as box:
        assert len(box.names) == 376
        team = [box.draw(rng, n) for n in ("Dragonite", "Tyranitar", "Starmie")]
        for m in team:
            m["item"] = ""
        assert box.valid([team]) == [True]
        bad = copy.deepcopy(team)
        bad[1] = copy.deepcopy(bad[0])
        assert box.valid([bad]) == [False]
        bad = copy.deepcopy(team)
        bad[0]["moves"] = ["Spore"]
        assert box.valid([bad]) == [False]
        bad = copy.deepcopy(team)
        bad[0]["ivs"] = dict.fromkeys(bad[0]["ivs"], 31)
        assert box.valid([bad]) == [False]
        before = copy.deepcopy(team[0])
        children = [box.mutate(before, rng, team[0]) for _ in range(100)]
        assert before == team[0]
        assert len({box.key(m) for m in children}) > 20
        assert {m["_prep"]["mutation"] for m in children} == {
            "moves",
            "item",
            "training",
            "nature",
            "ability",
            "specimen",
        }
        outcomes = box.valid([[m, *team[1:]] for m in children])
        assert any(outcomes)
        changed = copy.deepcopy(before)
        changed["_prep"]["attempts"] = 999
        assert box.key(before) == box.key(changed)
        changed["moves"].reverse()
        assert box.key(before) != box.key(changed)
