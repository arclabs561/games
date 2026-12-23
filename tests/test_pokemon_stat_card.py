import json
import os
from pathlib import Path

import pytest

from pokemon.stat_card import build


def test_early_stats_are_not_modern_evs():
    data = json.loads(Path("pokemon/results/stat-card.json").read_bytes())
    assert len(data["rows"]) == 20
    hypno = data["rows"][0]["arms"]["evolved"][0]
    assert hypno["species"] == "Hypno"
    assert hypno["stats"] == {"hp": 353, "atk": 167, "def": 226, "spe": 218, "spc": 316}
    assert hypno["dvs"] == {"hp": 5, "atk": 8, "def": 9, "spe": 8, "spc": 9}
    assert hypno["moves"] == ["Psychic", "Thunder Wave", "Seismic Toss", "Hypnosis"]
    assert "spd" not in hypno["stats"]
    for row in data["rows"]:
        for team in row["arms"].values():
            assert len(team) == 3
            for mon in team:
                assert len(mon["stats"]) == (5 if row["generation"] == 1 else 6)
                assert all(v > 0 for v in mon["stats"].values())
                assert (mon["dvs"] is None) == (row["generation"] >= 3)


@pytest.mark.skipif(not os.getenv("SHOWDOWN_SIM"), reason="Requires pinned simulator")
def test_stat_cards_reproduce_without_opponent_effects():
    deps = Path(os.environ["SHOWDOWN_SIM"]).resolve().parents[2]
    assert build(deps) == json.loads(Path("pokemon/results/stat-card.json").read_bytes())
