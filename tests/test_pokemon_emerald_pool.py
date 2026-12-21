"""Reachability tests use the pinned external pret source, never ROM data."""

import os
from pathlib import Path

import pytest

from pokemon.emerald_pool import pool


@pytest.fixture(scope="module")
def source():
    root = Path(os.environ.get("POKEEMERALD_SOURCE", "/tmp/frontier-pret"))
    if not root.exists():
        pytest.skip("Set POKEEMERALD_SOURCE to the pinned pret checkout")
    return root


def test_map_encounters_and_one_save_choices(source):
    result = pool(source)
    assert {
        "Mudkip",
        "Swampert",
        "Latios",
        "Beldum",
        "Metagross",
        "Lileep",
        "Anorith",
        "Ditto",
        "Pichu",
        "Azurill",
        "Shedinja",
        "Milotic",
        "Regice",
        "Sudowoodo",
    } <= result.keys()
    assert (
        not {
            "Bulbasaur",
            "Treecko",
            "Torchic",
            "Latias",
            "Mew",
            "Kyogre",
            "Alakazam",
            "Huntail",
            "Gorebyss",
            "Eevee",
            "Smeargle-Event",
        }
        & result.keys()
    )
    assert all("BattlePyramid" not in row["source"] for row in result.values())
    assert all("ALTERING_CAVE" not in row["source"] for row in result.values())
    assert "spare party slot" in " ".join(result["Shedinja"]["conditions"])


def test_evolution_level_boundary(source):
    assert "Salamence" not in pool(source, 49)
    result = pool(source, 50)
    assert result["Salamence"]["minimum_level"] == 50
    assert result["Salamence"]["evolution_route"] == ["Bagon", "Shelgon", "Salamence"]
    assert "Metagross" not in pool(source, 44)
    assert "Metagross" in pool(source, 45)
    assert "Snorunt" in result
    assert "low tide" in " ".join(result["Snorunt"]["conditions"])
