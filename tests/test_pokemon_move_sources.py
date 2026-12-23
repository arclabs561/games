"""Regression checks against the pinned Emerald acquisition tables."""

import pytest

from pokemon.move_sources import load
from tests.frontier_paths import EMERALD_ROOT


@pytest.fixture(scope="module")
def catalog():
    root = EMERALD_ROOT
    if not root.is_dir():
        pytest.skip("pret/pokeemerald checkout is not installed")
    return load(root)


def test_complete_species_and_source_counts(catalog):
    assert len(catalog) == 386
    assert not any(name.startswith("OLD_UNOWN") for name in catalog)
    assert "NONE" not in catalog and "EGG" not in catalog
    assert {
        key: sum(len(row[key]) for row in catalog.values())
        for key in ("levels", "machines", "tutors", "eggs", "evolves")
    } == {
        "levels": 3947,
        "machines": 8927,
        "tutors": 5309,
        "eggs": 973,
        "evolves": 184,
    }


def test_named_moves_and_breeding(catalog):
    assert [49, "BATON_PASS"] in catalog["MR_MIME"]["levels"]
    assert "EARTHQUAKE" in catalog["SWAMPERT"]["machines"]
    assert "ICE_PUNCH" in catalog["ALAKAZAM"]["tutors"]
    assert "DRAGON_DANCE" in catalog["CHARMANDER"]["eggs"]
    assert catalog["BULBASAUR"]["egg_groups"] == ["MONSTER", "GRASS"]
    assert catalog["BULBASAUR"]["gender"] == "PERCENT_FEMALE(12.5)"


def test_special_evolution_conditions(catalog):
    assert catalog["NINCADA"]["evolves"] == [
        ["EVO_LEVEL_NINJASK", "20", "NINJASK"],
        ["EVO_LEVEL_SHEDINJA", "20", "SHEDINJA"],
    ]
    assert ["EVO_BEAUTY", "170", "MILOTIC"] in catalog["FEEBAS"]["evolves"]
    assert len(catalog["TYROGUE"]["evolves"]) == 3
    assert ["EVO_ITEM", "ITEM_THUNDER_STONE", "RAICHU"] in catalog["PIKACHU"]["evolves"]
