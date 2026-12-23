import random

import pytest

from pokemon.national import BANNED, CORE, LEVELS, catalog, dex, partners, team
from pokemon.p12_panel import TowerPanel
from tests.frontier_paths import EMERALD_ROOT

ROOT = EMERALD_ROOT


@pytest.mark.skipif(not ROOT.exists(), reason="Pinned Emerald checkout required")
def test_open_level_national_pool():
    numbers = dex(ROOT)
    panel = TowerPanel(ROOT, open_level=60)
    pool = catalog(numbers, panel)
    assert len(numbers) == 386 and set(numbers) - {s["species"] for s in pool.values()} == BANNED
    assert len(pool) == 882
    assert [pool[i]["species"] for i in CORE] == ["Dragonite", "Tyranitar"]
    rows = partners(numbers, pool)
    assert len(rows) == 374
    for row in rows.values():
        for level in LEVELS:
            lineup = team(pool, row, level)
            assert all(m["level"] == level and min(m["ivs"].values()) < 31 for m in lineup)
            assert sum(m["item"] == "" for m in lineup) >= int(row["removed"])
    rng = random.Random("open-test")
    seen = {m["species"] for _ in range(512) for m in panel.draw(rng)[1]}
    assert {"Dragonite", "Tyranitar"} <= seen
    with pytest.raises(ValueError):
        TowerPanel(ROOT, open_level=55)
