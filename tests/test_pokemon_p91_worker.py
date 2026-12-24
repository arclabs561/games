"""The replay worker plays exactly the battles that emerald_worker.js plays."""

import json
import os
import subprocess
from pathlib import Path

import pytest

from pokemon.emerald_probe import schedule
from pokemon.emerald_streak import Streak
from pokemon.frontier_setup import verified_inputs
from pokemon.overnight import HERE, ask

DEPS = os.environ.get("EMERALD_DEPS")


@pytest.mark.skipif(not DEPS, reason="Set EMERALD_DEPS to the frontier-setup folder")
def test_replay_worker_matches_the_usual_worker():
    root, sim, _ = verified_inputs(Path(DEPS or ""))
    teams = [t["team"] for t in json.loads((HERE / "results/p91.json").read_bytes())["teams"]]
    tower = Streak(root)
    procs = [
        subprocess.Popen(
            ["node", str(HERE / script), str(sim), str(root)],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            text=True,
        )
        for script in ("emerald_worker.js", "p91_worker.js")
    ]
    try:
        for i, team in enumerate(teams):
            games = [dict(g, team=team) for g in schedule(tower, f"P91-same-{i}", 70, True)]
            usual = [dict(g, frontier=True, buildAware=True) for g in games]
            old = ask(procs[0], dict(games=usual))
            new = ask(procs[1], dict(play=games))
            keys = ("winner", "turn", "capped")
            assert [[r[k] for k in keys] for r in old] == [[r[k] for k in keys] for r in new]
    finally:
        for p in procs:
            p.kill()
            p.wait()
