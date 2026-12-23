import copy
import random

import pytest

from pokemon.facility_pyramid import recover, run
from tests.frontier_paths import EMERALD_ROOT


def team():
    return [
        dict(species=s, hp=100, maxhp=100, status="", pp=[0], maxpp=[5], item="Leftovers")
        for s in ("A", "B", "C")
    ]


def test_recovery_spends_once_and_never_revives():
    party = team()
    party[0]["hp"] = 0
    party[1]["hp"] = 10
    party[2]["hp"] = 40
    bag = dict(HYPER_POTION=1, ETHER=1)
    events = recover(party, bag)
    assert party[0]["hp"] == 0
    assert party[1]["hp"] == 100
    assert party[2]["hp"] == 40
    assert party[1]["pp"] == [5]
    assert len(events) == 2 and bag == dict(HYPER_POTION=0, ETHER=0)
    assert recover(party, bag) == []


@pytest.mark.skipif(not EMERALD_ROOT.exists(), reason="Requires Emerald source")
def test_endurance_state_and_stop():
    original = team()
    calls = []

    def battle(party, rival, **kwargs):
        calls.append(copy.deepcopy(party))
        assert all(m["item"] == "" for m in party)
        for mon in party:
            mon["hp"] -= 30
        return dict(party=party, winner="p2" if len(calls) == 3 else "p1", capped=False, turn=4)

    result = run(EMERALD_ROOT, original, random.Random(41), battle)
    assert len(calls) == 3 and result["summary"]["floors"] == 2
    assert calls[1][0]["hp"] == 70
    assert calls[2][0]["hp"] == 100
    assert calls[2][1]["hp"] == 40
    assert original == team()
    assert result["model"] == "endurance-proxy" and result["limitations"]
