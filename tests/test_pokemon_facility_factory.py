import random

import pytest

from pokemon.facility_factory import run
from tests.frontier_paths import EMERALD_ROOT


@pytest.mark.skipif(not EMERALD_ROOT.exists(), reason="Emerald source required")
def test_factory_rentals_exchanges_and_loss():
    def win(team, rival):
        assert len(team) == len(rival) == 3
        assert not {m["species"] for m in team} & {m["species"] for m in rival}
        assert all(m["level"] == 50 and set(m["ivs"].values()) == {3} for m in team + rival)
        return dict(winner="p1", capped=False, turn=4)

    first = run(EMERALD_ROOT, None, random.Random(3), win)
    assert first == run(EMERALD_ROOT, [{"ignored": True}], random.Random(3), win)
    assert first["summary"] == dict(wins=7, completed=True, rentals=6)
    assert len([e for e in first["events"] if e["kind"] == "battle"]) == 7
    assert any(e["kind"] == "exchange" for e in first["events"])
    lost = run(
        EMERALD_ROOT, None, random.Random(3), lambda a, b: dict(winner="p2", capped=False, turn=1)
    )
    assert lost["summary"]["wins"] == 0 and len(lost["events"]) == 2
