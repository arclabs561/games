"""The self-play player in Showdown battles: what it is told, and that it sees what the engine saw."""

import importlib.util
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from pokemon.ou import engine, serve

PLAYER = Path(__file__).parents[1] / "pokemon/ou/player.js"
needs_node = pytest.mark.skipif(not shutil.which("node"), reason="needs node")


def can_replay() -> bool:
    """Everything a comparison with the engine needs, none of which this repository holds."""
    try:
        engine.library()
        serve.binary()
    except FileNotFoundError:
        return False
    built = (engine.root() / "deps/pokemon-showdown/dist/sim").exists()
    return built and bool(shutil.which("node")) and importlib.util.find_spec("torch") is not None


ASKED = """
const {watcher} = require(process.argv[1]);
const sent = [];
const battle = {
  inputLog: [">player p1 " + JSON.stringify({name: "a", team: "MINE"}),
             ">player p2 " + JSON.stringify({name: "b", team: "THEIRS"})],
  log: ["|split|p2", "|switch|p2a: Mew|Mew|301/341", "|switch|p2a: Mew|Mew|89/100"],
  send: (type, data) => sent.push(type),
};
const side = {battle, id: "p1", name: "a", activeRequest: {side: "mine"}};
const look = watcher(7), out = [look(side)];
battle.send("sideupdate", "p2\\n|error|[Invalid choice] theirs");
battle.send("sideupdate", "p1\\n|-activate|p1a: Abra|move: Struggle");
battle.send("sideupdate", "p1\\n|request|{}");
battle.log.push("|turn|2");
out.push(look(side));
console.log(JSON.stringify({out, sent}));
"""


@needs_node
def test_the_player_is_told_only_what_its_side_was_sent():
    run = subprocess.run(["node", "-e", ASKED, str(PLAYER)], capture_output=True, check=True)
    got = json.loads(run.stdout)
    first, second = got["out"]
    request = '|request|{"side":"mine"}'
    assert first["start"] == {"name": "a", "team": "MINE", "seed": 7}
    assert first["writes"] == [["|switch|p2a: Mew|Mew|89/100", request]]
    assert second["start"] is None
    # Its own private line, then the new public lines with the request. Nothing of the other side's.
    assert second["writes"] == [["|-activate|p1a: Abra|move: Struggle"], ["|turn|2", request]]
    assert got["sent"] == ["sideupdate"] * 3  # the battle's own listener still hears everything


def test_an_action_without_a_command_is_never_chosen():
    mask = np.array([1, 0, 0, 0, 0, 0, 1, 1, 0, 0, 0])
    legal = serve.legal_actions(mask, {0: "switch Mew", 1: "switch Abra", 6: "move cut"})
    assert legal.nonzero()[0].tolist() == [0, 6]
    with pytest.raises(RuntimeError):
        serve.legal_actions(mask, {})


@pytest.mark.skipif(not can_replay(), reason="needs torch, node and the built gen3ai checkout")
def test_showdown_shows_the_network_what_the_engine_showed_it(tmp_path, monkeypatch):
    from pokemon.ou import parity
    from pokemon.ou.net import Net, torch

    saved = tmp_path / "net.pt"
    weights = dict(width=32, heads=2, layers=2)
    torch.save(dict(settings=weights, average=Net(32, 2, 2).state_dict()), saved)
    monkeypatch.setenv("OU_PYTHON", sys.executable)
    os.environ.setdefault("OU_THREADS", "1")
    # A trapper that taunts, against two that know nothing but Splash: refused switches and
    # Struggle, the two things the battle tells one side and leaves out of its log.
    trap = "Dugtrio||Leftovers|ArenaTrap|taunt,splash||252,,,,,|M||||"
    idle = "Abra||Leftovers|Synchronize|splash|||M||||]Electrode||Leftovers|Static|splash|||M||||"
    pool = json.loads((engine.library().parents[5] / "teams.json").read_text())["test"][:6]
    for teams, battles in (([trap, idle], 2), (pool, 6)):
        out = parity.compare(teams, battles, str(saved))
        assert not out["errors"]
        assert (out["same"], out["outcomes"]) == (out["decisions"], 0), out["differ"]
        assert out["decisions"] > 20
        if teams[0] == trap:
            assert out["refused"] > 0


@pytest.mark.skipif(not importlib.util.find_spec("torch"), reason="needs torch")
def test_a_pair_against_kakuna_exchanges_the_teams_and_nothing_else():
    from pokemon.ou import versus

    teams = [f"team {i}" for i in range(9)]
    rows = versus.requests(teams, 6, 0)
    mine = [q["teams"][q["seat"]] for q in rows]
    foes = [q["teams"][1 - q["seat"]] for q in rows]
    for a in range(0, 12, 2):
        assert (mine[a], foes[a]) == (foes[a + 1], mine[a + 1]) and mine[a] != foes[a]
        assert rows[a]["seed"] == rows[a + 1]["seed"] and rows[a]["seat"] == rows[a + 1]["seat"]
    assert sum(q["seat"] for q in rows) == 6
    again = versus.requests(teams, 6, 1)
    assert [q["seed"] for q in again] != [q["seed"] for q in rows]
