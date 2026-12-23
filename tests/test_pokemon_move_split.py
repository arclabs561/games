import pytest

from pokemon.move_split import split
from tests.frontier_paths import EMERALD_ROOT, SHOWDOWN_ROOT


@pytest.mark.skipif(
    not EMERALD_ROOT.exists() or not SHOWDOWN_ROOT.exists(), reason="Requires pinned dependencies"
)
def test_emerald_move_types_and_generation_boundary():
    data = split(EMERALD_ROOT, SHOWDOWN_ROOT)
    assert data["audit"]["checked"] == data["audit"]["agreements"] == 354
    assert data["audit"]["mismatches"] == []
    rows = {m["name"]: m["generations"] for m in data["moves"]}
    assert [r["category"] for r in rows["Bite"]] == ["Physical", "Special", "Special", "Physical"]
    assert [r["category"] for r in rows["Shadow Ball"]] == [None, "Physical", "Physical", "Special"]
    assert rows["Mud-Slap"][2]["category"] == "Physical"
    assert rows["Mud-Slap"][3]["category"] == "Special"
    assert rows["Dragon Claw"][0]["available"] is False
    assert rows["Waterfall"][2]["category"] == "Special"
    assert rows["Waterfall"][3]["category"] == "Physical"
    exceptions = {r["move"] for r in data["audit"]["exceptions"]}
    assert {"Hidden Power", "Weather Ball", "Seismic Toss", "Beat Up"} <= exceptions
