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


def test_single_save_by_name(source):
    import re

    from pokemon.emerald_pool import BANNED, name

    pokedex = (source / "include/constants/pokedex.h").read_text()
    local = {
        name(key)
        for key in re.findall(
            r"HOENN_DEX_(\w+),",
            pokedex[
                pokedex.index("HOENN_DEX_TREECKO") : pokedex.index("HOENN_DEX_DEOXYS,")
                + len("HOENN_DEX_DEOXYS,")
            ],
        )
    }
    assert len(local) == 202
    # National additions listed by Emerald Only, including the in-game trade.
    extra = set(
        """Meowth Persian Ditto Hoothoot Noctowl Ledyba Ledian Spinarak Ariados Mareep
    Flaaffy Ampharos Sudowoodo Aipom Sunkern Sunflora Wooper Quagsire Pineco Forretress
    Gligar Snubbull Granbull Shuckle Teddiursa Ursaring Remoraid Octillery Houndour Houndoom
    Stantler Smeargle Miltank""".split()
    )
    missing = set(
        """Golem Machamp Alakazam Kingdra Huntail Gorebyss Surskit Masquerain Meditite
    Medicham Roselia Zangoose Lunatone Jirachi Deoxys""".split()
    )
    union = (local - missing) | extra
    assert len(union) == 220
    save = union - set(
        "Treecko Grovyle Sceptile Torchic Combusken Blaziken Latias Wigglytuff".split()
    )
    assert len(save) == 212 and save & BANNED == {"Groudon", "Kyogre", "Rayquaza"}
    assert set(pool(source)) == save - BANNED
    assert set(pool(source, moon="Wigglytuff")) == save - BANNED - {"Delcatty"} | {"Wigglytuff"}
