"""Showdown's Gen 3 damage against the real game's code. Needs both checkouts and a C compiler."""

import shutil

import pytest

from pokemon.cartridge.damage import DEPS, compare


@pytest.mark.skipif(
    not (DEPS / "pokeemerald/src").exists()
    or not (DEPS / "showdown/dist/sim").exists()
    or not shutil.which("cc"),
    reason="needs pokeemerald, a built Showdown and a C compiler",
)
def test_showdown_matches_the_games_damage_apart_from_known_rounding():
    rows = compare(3000, 1)
    gaps = [int(r["showdown"]) - int(r["game"]) for r in rows]
    # The two differ in about 1 attack in 100. A mistake in either side's set-up shows in far more.
    assert sum(g != 0 for g in gaps) / len(gaps) < 0.02
    # Immunity, weather, screens, burn, critical hits and items all came up.
    assert any(r["game"] == "0" for r in rows)
    for name in ("weather", "reflect", "lightscreen", "crit", "flashfire"):
        assert any(r[name] != "0" for r in rows), name
    # The game rounds after each type, so Water into Water and Ground can lose a point.
    pair = [r for r in rows if {r["d.type1"], r["d.type2"]} == {"TYPE_water", "TYPE_ground"}]
    assert {int(r["showdown"]) - int(r["game"]) for r in pair} >= {0, 1}
