"""Pinned-source land generation contract and RNG word-order checks."""

import pytest

from pokemon.emerald_encounters import _Rng, gift, gifts, roll, tables
from tests.frontier_paths import EMERALD_ROOT

ROOT = EMERALD_ROOT


def test_rng_words():
    rng = _Rng(0)
    assert rng.draw("first") == 0
    assert rng.state == 24691
    assert rng.draw("second") == 59774
    with pytest.raises(ValueError):
        _Rng(-1)


@pytest.mark.skipif(not ROOT.exists(), reason="Pinned Emerald source unavailable")
def test_route101_creation():
    result = roll(ROOT, "MAP_ROUTE101", 0)
    assert result["species"] == "WURMPLE"
    assert result["level"] == 2
    assert result["pid"] == 4231227355
    assert result["nature"] == "Bold"
    assert result["gender"] == "M"
    assert result["ability"] == "SHIELD_DUST"
    assert result["ivs"] == dict(hp=12, atk=25, **{"def": 27}, spe=30, spa=2, spd=31)
    trace = result["trace"]
    assert [d["purpose"] for d in trace[:3]] == ["slot", "level", "nature"]
    for i in range(3, len(trace) - 2, 2):
        pid = trace[i]["value"] | trace[i + 1]["value"] << 16
        assert (pid % 25 == trace[2]["value"] % 25) == (i == len(trace) - 4)
    assert trace[-1]["state"] == result["final_state"]


@pytest.mark.skipif(not ROOT.exists(), reason="Pinned Emerald source unavailable")
def test_supported_maps_are_ordinary_land():
    source = tables(ROOT)
    assert "MAP_ROUTE101" in source
    assert all(len(slots) == 12 for slots in source.values())
    assert not any("SAFARI" in name or "BATTLE_" in name for name in source)
    source["MAP_ROUTE101"].clear()
    assert len(tables(ROOT)["MAP_ROUTE101"]) == 12


@pytest.mark.skipif(not ROOT.exists(), reason="Pinned Emerald source unavailable")
def test_gifts_follow_create_box_mon_order():
    catalog = gifts(ROOT)
    assert set(catalog) == {
        "TREECKO",
        "TORCHIC",
        "MUDKIP",
        "BELDUM",
        "CASTFORM",
        "LILEEP",
        "ANORITH",
        "CYNDAQUIL",
        "TOTODILE",
        "CHIKORITA",
    }
    mon = gift(ROOT, "BELDUM", 0)
    assert mon["level"] == 5
    assert mon["gender"] == "N"
    assert mon["ability"] == "CLEAR_BODY"
    assert mon["pid"] == 59774 << 16
    assert [d["purpose"] for d in mon["trace"]] == [
        "pid_low",
        "pid_high",
        "ivs_hp_atk_def",
        "ivs_spe_spa_spd",
    ]
    assert gift(ROOT, "CASTFORM", 0)["held_item"] == "MYSTIC_WATER"
    assert not any("UNUSED" in m or "ALTERING_CAVE" in m for m in tables(ROOT))
    with pytest.raises(KeyError):
        gift(ROOT, "WYNAUT", 0)
