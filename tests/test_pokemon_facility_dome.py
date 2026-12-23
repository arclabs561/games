import copy
import json
import random
from pathlib import Path

import pytest

from pokemon.facility_dome import run, select
from tests.frontier_paths import EMERALD_ROOT


def test_species_preview_selects_covering_pair():
    team = [{"species": s} for s in ["Water", "Fire", "Grass"]]
    rival = [{"species": "Fire"}, {"species": "Water"}]
    assert select(team, rival, {s: [s.lower()] for s in ["Water", "Fire", "Grass"]}) == (0, 2)


@pytest.mark.skipif(not EMERALD_ROOT.exists(), reason="Requires pinned Emerald source")
def test_full_bracket_and_fresh_parties():
    data = json.loads(Path("pokemon/results/p14.json").read_text())
    team = next(iter(data["teams"].values()))
    original = copy.deepcopy(team)
    calls = []

    def battle(left, right, **kwargs):
        assert len(left) == len(right) == 2
        assert not any("hp" in m for m in left + right)
        calls.append(kwargs)
        left[0]["hp"] = 0
        return dict(winner="p1", capped=False, turn=1)

    result = run(EMERALD_ROOT, team, random.Random(4), battle)
    assert team == original
    assert result["summary"]["battles"] == len(calls) == 15
    assert [sum(e["round"] == r for e in result["events"]) for r in range(1, 5)] == [8, 4, 2, 1]
    assert len({e["winner"] for e in result["events"] if e["round"] == 1}) == 8
    assert result == run(EMERALD_ROOT, team, random.Random(4), battle)
