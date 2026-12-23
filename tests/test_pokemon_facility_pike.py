import random

import pytest

from pokemon.facility_pike import heal, room, run
from tests.frontier_paths import EMERALD_ROOT


def test_healing_restores_fainted_and_pp():
    mon = dict(hp=0, maxhp=100, status="tox", pp=[0])
    heal(mon)
    assert mon == dict(hp=100, maxhp=100)


def test_hint_suppresses_double_with_one_survivor():
    class Draws:
        def randrange(self, n):
            return 0 if n == 3 else 7

    assert room(Draws(), [dict(hp=1), dict(hp=0), dict(hp=0)]) == (0, 2)


@pytest.mark.skipif(not EMERALD_ROOT.exists(), reason="Requires Emerald source")
def test_loss_stops_and_carries_damage():
    team = [dict(species=s, hp=100, maxhp=100) for s in ("A", "B", "C")]

    def battle(party, rival, **kwargs):
        party[0]["hp"] = 0
        return dict(winner="p2", capped=False, party=party, turn=2)

    result = run(EMERALD_ROOT, team, random.Random(1), battle)
    assert not result["completed"]
    assert result["battles"] == 1
    assert result["party"][0]["hp"] == 0
    assert team[0]["hp"] == 100
    assert result["fidelity"] == "proxy"
