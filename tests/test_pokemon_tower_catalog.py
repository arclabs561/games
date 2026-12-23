import pytest

from pokemon.tower_catalog import catalog
from tests.frontier_paths import EMERALD_ROOT


def test_pinned_frontier_catalog():
    root = EMERALD_ROOT
    if not root.exists():
        pytest.skip("Pinned Emerald source unavailable")
    sets, trainers = catalog(root)
    assert len(sets) == 882 and len(trainers) == 300
    assert sets[0]["species"] == "SUNKERN"
    assert sets[0]["moves"] == ["MEGA_DRAIN", "HELPING_HAND", "SUNNY_DAY", "LIGHT_SCREEN"]
    assert sets[0]["item"] == "LAX_INCENSE"
    assert sets[0]["nature"] == "RELAXED"
    assert sets[0]["evs"] == {"hp": 255, "atk": 0, "def": 0, "spe": 0, "spa": 255, "spd": 0}
    assert sets[2]["moves"] == ["TACKLE", "STRING_SHOT", "NONE", "NONE"]
    assert len(trainers[0]) == 62
    assert len(trainers[299]) == 95
    assert all(sum(s["evs"].values()) <= 510 for s in sets.values())
    assert all(i in sets for pool in trainers.values() for i in pool)


def test_reject_wrong_revision(tmp_path, monkeypatch):
    monkeypatch.setattr("pokemon.tower_catalog.subprocess.check_output", lambda *a, **k: "wrong")
    with pytest.raises(ValueError, match="revision"):
        catalog(tmp_path)
