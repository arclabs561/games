import copy
import json
from pathlib import Path

import pytest

from pokemon.emerald_eligibility import routes, validate
from pokemon.emerald_pool import BANNED, pool
from tests.frontier_paths import EMERALD_ROOT


def team():
    sets = json.loads((Path(__file__).parents[1] / "pokemon/results/width.json").read_bytes())[
        "sets"
    ]
    return [copy.deepcopy(sets[n]) for n in ("Salamence", "Metagross", "Swampert")]


def test_pseudo_routes_and_level_gate():
    assert routes()["Salamence"]["minimum_level"] == 50
    assert routes()["Metagross"]["minimum_level"] == 45
    assert "Dragonite" not in routes() and "Tyranitar" not in routes()
    validate(team())
    t = team()
    t[0]["level"] = 49
    with pytest.raises(ValueError, match="Level"):
        validate(t)
    t[0]["level"] = 51
    with pytest.raises(ValueError, match="Level"):
        validate(t)


def test_cartridge_ev_limits_and_clauses():
    t = team()
    t[0]["evs"] = {k: 255 if k in ("hp", "atk") else 0 for k in t[1]["evs"]}
    validate(t)
    t[0]["evs"]["spe"] = 1
    with pytest.raises(ValueError, match="total"):
        validate(t)
    t = team()
    t[0]["item"] = "Choice Band"
    t[1]["item"] = "choiceband"
    with pytest.raises(ValueError, match="held item"):
        validate(t)
    t = team()
    t[2] = t[0]
    with pytest.raises(ValueError, match="Duplicate species"):
        validate(t)


def test_source_catalog_and_bans():
    root = EMERALD_ROOT
    if not root.exists():
        pytest.skip("Requires pinned Emerald source")
    actual = pool(root)
    assert set(actual) == set(routes())
    assert {n: r["minimum_level"] for n, r in actual.items()} == {
        n: r["minimum_level"] for n, r in routes().items()
    }
    source = (root / "src/frontier_util.c").read_text()
    body = source.split("const u16 gFrontierBannedSpecies[] =", 1)[1].split("};", 1)[0]
    import re

    from pokemon.emerald_pool import name

    assert {name(n) for n in re.findall(r"SPECIES_\w+", body)} == BANNED
    assert "Wigglytuff" not in routes() and "Delcatty" in routes()
    assert "Latias" not in routes() and "Latios" in routes()
    assert "Sceptile" not in routes() and "Blaziken" not in routes()
