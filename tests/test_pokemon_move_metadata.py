"""Verify move facts against the local Emerald source checkout."""

import os
from pathlib import Path

import pytest

from pokemon.move_metadata import metadata


@pytest.fixture(scope="module")
def moves():
    root = Path(os.environ.get("POKEEMERALD_SOURCE", "/tmp/frontier-pret"))
    if not root.exists():
        pytest.skip("Set POKEEMERALD_SOURCE to the pret checkout")
    return metadata(root)


def test_complete_gen_three_categories(moves):
    assert len(moves) == 354
    assert "NONE" not in moves
    assert moves["SHADOW_BALL"]["category"] == "Physical"
    assert moves["BITE"]["category"] == "Special"
    assert moves["FIRE_PUNCH"]["category"] == "Special"
    assert moves["SWORDS_DANCE"]["category"] == "Status"


def test_emerald_facts_not_modern_move_values(moves):
    quake = moves["EARTHQUAKE"]
    assert (quake["power"], quake["accuracy"], quake["pp"]) == (100, 100, 10)
    assert quake["target"] == "FOES_AND_ALLY"
    assert moves["SURF"]["power"] == 95
    assert moves["SURF"]["target"] == "BOTH"
    assert moves["QUICK_ATTACK"]["priority"] == 1
    assert moves["COUNTER"]["priority"] == -5
    assert moves["ICE_BEAM"]["secondary_chance"] == 10
    assert "MAKES_CONTACT" in moves["TACKLE"]["flags"]
    assert "MAKES_CONTACT" not in quake["flags"]


def test_special_damage_and_names_are_explicit(moves):
    assert moves["HIDDEN_POWER"]["power_kind"] == "variable"
    assert "IVs" in moves["HIDDEN_POWER"]["caveats"][0]
    assert moves["SEISMIC_TOSS"]["power_kind"] == "special_damage"
    assert moves["FISSURE"]["effect"] == "OHKO"
    assert moves["AERIAL_ACE"]["accuracy"] == 0
    assert moves["AERIAL_ACE"]["caveats"]
    assert moves["DOUBLE_SLAP"]["name"] == "Doubleslap"
    assert all(row["effect"] and row["target"] for row in moves.values())
