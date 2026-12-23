import json
import subprocess

import pytest

from pokemon.emerald_probe import schedule
from pokemon.emerald_streak import Streak
from pokemon.overnight import HERE, ask
from tests.frontier_paths import EMERALD_ROOT, SHOWDOWN_ROOT


@pytest.mark.skipif(
    not (EMERALD_ROOT.exists() and SHOWDOWN_ROOT.exists()), reason="Requires pinned simulator"
)
def test_human_commands_replay_scripted_battle_and_reject_illegal():
    root = EMERALD_ROOT
    sim = SHOWDOWN_ROOT
    team = json.loads((HERE / "results/p62.json").read_bytes())["teams"][0]["team"]
    game = dict(schedule(Streak(root), "tower-human-fixture", 7, True)[0], team=team, frontier=True)
    with subprocess.Popen(
        ["node", str(HERE / "emerald_worker.js"), str(sim), str(root)],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        text=True,
    ) as proc:
        result = ask(proc, dict(games=[game]))[0]
        assert proc.stdin is not None
        proc.stdin.close()
        proc.wait(timeout=5)
    with subprocess.Popen(
        ["node", str(HERE / "tower_play.js"), str(sim), str(root)],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        text=True,
    ) as proc:
        state = ask(proc, dict(start=game))
        assert not state.get("error") and state["choices"]
        bad = ask(proc, dict(choice="move 99"))
        assert bad["error"] and bad["turn"] == state["turn"]
        for own, _foe in result["commands"]:
            if not own:
                continue
            assert own in [r["command"] for r in state["choices"]]
            state = ask(proc, dict(choice=own))
            assert not state.get("error")
            assert all("item" not in str(k) for k in state["foe"])
        assert (
            state["ended"]
            and state["winner"] == result["winner"]
            and state["turn"] == result["turn"]
        )
        assert all(
            "pp" in m and "maxpp" in m and "type" in m for p in state["own"] for m in p["moves"]
        )
        assert proc.stdin is not None
        proc.stdin.close()
        proc.wait(timeout=5)
