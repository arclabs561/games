import random

import pytest

from pokemon.emerald_streak import Streak, fixed_iv
from tests.frontier_paths import EMERALD_ROOT


@pytest.fixture(scope="module")
def tower():
    root = EMERALD_ROOT
    if not root.exists():
        pytest.skip("Pinned Emerald source unavailable")
    return Streak(root)


def test_trainer_ranges_and_ivs(tower):
    assert tower.ranges[0] == [
        (0, 99),
        (80, 119),
        (100, 139),
        (120, 159),
        (140, 179),
        (160, 199),
        (180, 219),
        (200, 299),
    ]
    assert [fixed_iv(i) for i in [0, 99, 100, 120, 140, 160, 180, 200, 220, 299]] == [
        3,
        3,
        6,
        9,
        12,
        15,
        18,
        21,
        31,
        31,
    ]
    for wins in range(0, 140, 7):
        block = tower.block(random.Random(wins), wins)
        assert block == tower.block(random.Random(wins), wins)
        ordinary = [i for i, _ in block if i != 1022]
        assert len(ordinary) == len(set(ordinary))
        for j, (trainer, team) in enumerate(block):
            if trainer == 1022:
                continue
            lo, hi = tower.ranges[j == 6][min(wins // 7, 7)]
            assert lo <= trainer <= hi
            assert all(set(m["ivs"].values()) == {fixed_iv(trainer)} for m in team)
            assert len({m["species"] for m in team}) == 3
            items = [m["item"] for m in team if m["item"]]
            assert len(items) == len(set(items))


def test_brains(tower):
    silver = tower.block(random.Random(1), 28)[-1]
    gold = tower.block(random.Random(1), 63)[-1]
    assert silver[0] == gold[0] == 1022
    assert [m["species"] for m in silver[1]] == ["Alakazam", "Entei", "Snorlax"]
    assert [m["species"] for m in gold[1]] == ["Raikou", "Latios", "Snorlax"]
    assert silver[1][0]["evs"]["spe"] == 152
    assert gold[1][1]["evs"]["def"] == 252
    assert gold[1][1]["moves"] == ["Psychic", "Calm Mind", "Recover", "Dragon Claw"]
    assert tower.block(random.Random(1), 98)[-1][0] == 1022
    with pytest.raises(ValueError):
        tower.block(random.Random(1), 1)


def test_every_eligible_template_has_species_metadata(tower):
    assert tower.species["BULBASAUR"][0][0] == "OVERGROW"
    for i, m in tower.sets.items():
        if i <= 849:
            assert m["species"] in tower.species
            assert len(tower.species[m["species"]][0]) == 2
