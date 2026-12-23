import json
import subprocess
from pathlib import Path

import pytest

from pokemon.overnight import HERE

SIM = Path("/tmp/p3-dome/pokemon-showdown/dist/sim")


@pytest.mark.skipif(not SIM.exists(), reason="Local Showdown required")
def test_doubles_targets_replacements_and_replay():
    base = dict(level=100, nature="Hardy", evs={}, ivs={"hp": 20}, item="")
    team = [
        dict(base, species=s, ability=a, moves=["Tackle"])
        for s, a in [
            ("Snorlax", "Immunity"),
            ("Tauros", "Intimidate"),
            ("Raticate", "Guts"),
            ("Linoone", "Pickup"),
        ]
    ]
    game = dict(team=team, rival=team, seed=[1, 2, 3, 4], trace=True)
    p = subprocess.run(
        ["node", str(HERE / "p26_worker.js"), str(SIM)],
        input=json.dumps({"games": [game, game]}) + "\n",
        capture_output=True,
        text=True,
        check=True,
        timeout=30,
    )
    a, b = json.loads(p.stdout)
    assert a == b and a["active"] == [2, 2] and not a["capped"]
    assert a["winner"] in ("p1", "p2") and a["fallback"] == 0
    assert sum(line.startswith("|switch|") for line in a["log"]) >= 6
    assert any("|move|p1a:" in line and "|p2" in line for line in a["log"])
