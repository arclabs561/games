"""Source-backed ordinary Tower sampling checks."""

import random

import pytest

from pokemon.p12_panel import TowerPanel, display
from tests.frontier_paths import EMERALD_ROOT


def test_showdown_name():
    assert display("SMELLING_SALT") == "Smelling Salts"


def test_source_panel():
    root = EMERALD_ROOT
    if not root.exists():
        pytest.skip("Pinned Emerald checkout unavailable")
    panel = TowerPanel(root)
    first, second = random.Random(180), random.Random(180)
    seen = set()
    for _ in range(2000):
        trainer, team = panel.draw(first)
        assert (trainer, team) == panel.draw(second)
        seen.add(trainer)
        assert 200 <= trainer < 300
        assert len({m["species"] for m in team}) == 3
        items = [m["item"] for m in team if m["item"]]
        assert len(items) == len(set(items))
        for mon in team:
            assert mon["level"] == 50
            assert set(mon["ivs"].values()) == {21 if trainer < 220 else 31}
            assert sum(mon["evs"].values()) <= 510
            assert mon["ability"] not in ("None", "")
            assert mon["gender"] in ("M", "F", "N")
            assert 1 <= len(mon["moves"]) <= 4
            assert mon["happiness"] == (0 if "Frustration" in mon["moves"] else 255)
    assert seen == set(range(200, 300))
