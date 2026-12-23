"""Source integration checks for Emerald resource scarcity."""

import pytest

from pokemon.move_inventory import inventory
from tests.frontier_paths import EMERALD_ROOT


@pytest.fixture
def resources():
    root = EMERALD_ROOT
    if not (root / "include/constants/tms_hms.h").exists():
        pytest.skip("pret pokeemerald checkout unavailable")
    return inventory(root)


def test_machine_supply(resources):
    machines = resources["machines"]
    assert len(machines) == 58
    assert machines["EARTHQUAKE"]["id"] == "TM26"
    assert machines["EARTHQUAKE"]["repeatable"]
    assert "91–100" in machines["EARTHQUAKE"]["routes"][-1]["condition"]
    assert not machines["SHADOW_BALL"]["repeatable"]
    assert machines["ICE_BEAM"]["cost"] == "4000 coins"
    assert machines["SURF"]["id"] == "HM03"
    assert not machines["SURF"]["consumed"]
    assert machines["RETURN"]["repeatable"]


def test_tutor_supply(resources):
    tutors = resources["tutors"]
    assert len(tutors) == 30
    assert tutors["ROCK_SLIDE"]["cost"] == "48 BP"
    assert tutors["ICE_PUNCH"]["repeatable"]
    assert not tutors["MIMIC"]["repeatable"]
    ids = [r["id"] for group in resources.values() for r in group.values()]
    assert len(set(ids)) == len(ids)
