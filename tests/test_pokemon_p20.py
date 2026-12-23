import json
import subprocess
from pathlib import Path

import pytest

from pokemon.emerald_probe import WORKER
from pokemon.p20 import Tower, ladder, streak

SIM = Path("/tmp/p3-dome/pokemon-showdown/dist/sim")
ROOT = Path("/tmp/frontier-pret")


@pytest.mark.skipif(not (SIM.exists() and ROOT.exists()), reason="Pinned fixture sources")
def test_ladder_with_unchanged_worker_and_first_move_control():
    panel = ladder(Tower(ROOT, 100), 1107)
    assert [i + 1 for i, p in enumerate(panel) if p["trainer"] == 1022] == [35, 70]

    def mon(species):
        return dict(species=species, level=100, moves=["Splash", "Tackle"])

    team = [mon(s) for s in ("Magikarp", "Feebas", "Sunkern")]
    first = dict(panel[0], team=team)
    first["rival"] = [
        dict(species=s, ability="Synchronize", nature="Modest", level=100, moves=["Psychic"])
        for s in ["Alakazam", "Gardevoir", "Espeon"]
    ]
    a = dict(games=[dict(first, opening="switch 2"), dict(first, opening="move 1")])
    b = dict(ladder=[first] * 70, team=team, program=[])
    raw = subprocess.check_output(
        ["node", str(WORKER), str(SIM)],
        input="".join(json.dumps(v) + "\n" for v in [a, b, b]),
        text=True,
        timeout=20,
    )
    choices, path, repeat = map(json.loads, raw.splitlines())
    assert [r["commands"][0][0] for r in choices] == ["switch 2", "move 1"]
    assert path == repeat and streak(path) == 0 and len(path) == 1
    with pytest.raises(ValueError, match="after loss"):
        streak(path + path)
