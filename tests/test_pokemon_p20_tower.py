import random
from typing import Any, cast

import pytest

from pokemon.emerald_streak import fixed_iv
from pokemon.p20_tower import Tower
from tests.frontier_paths import EMERALD_ROOT

ROOT = EMERALD_ROOT
pytestmark = pytest.mark.skipif(not ROOT.exists(), reason="Pinned Emerald checkout required")


def test_progression_and_brains():
    tower = Tower(ROOT, 100)
    schedule = [pair for w in range(0, 105, 7) for pair in tower.block(random.Random(w), w)]
    assert [i + 1 for i, (t, _) in enumerate(schedule) if t == 1022] == [35, 70, 105]
    assert [m["species"] for m in schedule[34][1]] == ["Alakazam", "Entei", "Snorlax"]
    assert [m["species"] for m in schedule[69][1]] == ["Raikou", "Latios", "Snorlax"]
    assert all(m["level"] == 100 for _, team in schedule for m in team)
    for wins in range(0, 105, 7):
        block = schedule[wins : wins + 7]
        ids = [t for t, _ in block if t != 1022]
        assert len(ids) == len(set(ids))
        for j, (t, team) in enumerate(block):
            if t == 1022:
                continue
            lo, hi = tower.ranges[j == 6][min(wins // 7, 7)]
            assert lo <= t <= hi
            assert all(set(m["ivs"].values()) == {fixed_iv(t)} for m in team)
            assert len({m["species"] for m in team}) == 3
            items = [m["item"] for m in team if m["item"]]
            assert len(items) == len(set(items))
            assert all(m["happiness"] == (0 if "Frustration" in m["moves"] else 255) for m in team)


def test_open_pool_and_reproducibility():
    tower = Tower(ROOT, 50)
    assert tower.open_level == 60
    assert tower.block(random.Random(8), 56) == tower.block(random.Random(8), 56)
    seen = {
        m["species"]
        for i in range(100)
        for _, team in tower.block(random.Random(i), 56)
        for m in team
    }
    assert {"Dragonite", "Tyranitar"} <= seen
    with pytest.raises(ValueError):
        tower.block(random.Random(0), 1)
    for bad in [0, 101, 60.5, True]:
        with pytest.raises(ValueError):
            Tower(ROOT, cast(Any, bad))
