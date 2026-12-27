import json
import subprocess
from pathlib import Path

import numpy as np
import pytest

from pokemon.evolve import battles, coevolve

SIM = battles.DEPS / "showdown/dist/sim"


@pytest.mark.skipif(not SIM.exists(), reason="needs the built simulator")
def test_look_ahead_uses_only_what_the_player_has_seen(tmp_path):
    rng = np.random.default_rng(3)
    cases = []
    for game in battles.TWO_GAMES:
        pool = coevolve.Teams(game, rng).pool
        for seed in range(2):
            six = [pool.sets[i] for i in rng.permutation(len(pool.sets))[:6]]
            g = dict(team=six[:3], rival=six[3:], seed=[1, 2, 3, seed])
            cases.append(dict(g=g, rules=pool.spec["rules"]["simulator"], sets=pool.sets))
    (tmp_path / "cases.json").write_text(json.dumps(cases))
    script = Path(__file__).with_name("pokemon_ahead.js")
    done = subprocess.run(
        ["node", script, SIM, battles.HERE / "general/race.js", tmp_path / "cases.json"],
        capture_output=True, text=True, timeout=300,
    )  # fmt: skip
    assert done.returncode == 0, done.stderr
    out = json.loads(done.stdout)
    # Other hidden facts change neither the choice nor any measured gain.
    assert out["first"] == 4 and out["asked"] > 5
    assert out["firstMoved"] == out["moved"] == 0
    # Trials leave the battle and the program's own play as they were.
    assert out["live"] == out["never"] == 0
    # What the opponent does tells which player of the library it is.
    assert np.mean(out["trust"]) > 0.7, out["trust"]
