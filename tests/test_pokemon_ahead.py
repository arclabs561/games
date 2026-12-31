import json
import subprocess
from pathlib import Path

import numpy as np
import pytest

from pokemon.evolve import battles, coevolve

SIM = battles.DEPS / "showdown/dist/sim"


@pytest.mark.skipif(not SIM.exists(), reason="needs the built simulator")
@pytest.mark.parametrize("cover", [None, "0.5"])
def test_look_ahead_uses_only_what_the_player_has_seen(tmp_path, cover):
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
        ["node", script, SIM, battles.HERE / "general/race.js", tmp_path / "cases.json", *([cover] if cover else [])],
        capture_output=True, text=True, timeout=300,
    )  # fmt: skip
    assert done.returncode == 0, done.stderr
    out = json.loads(done.stdout)
    # Other hidden facts change neither the choice nor any measured gain.
    assert out["first"] == 4 and out["asked"] > 5
    assert out["firstMoved"] == out["moved"] == 0
    # Trials leave the battle and the program's own play as they were.
    assert out["live"] == out["never"] == 0
    # What the opponent does tells which player of the library it is. With `cover` all of them answer, and none is trusted more.
    assert cover or np.mean(out["trust"]) > 0.7, out["trust"]


def test_guard_counts_the_worst_answer_for_that_share():
    # Two players may answer, in two copies. The first option is best on average (+1) and bad against the second player (-2).
    risky, safe, usual = [[4, 4], [-2, -2]], [[1, 0], [0, 1]], [[0, 0], [0, 0]]
    code = f"const {{guarded}} = require({json.dumps(str(battles.HERE / 'ahead'))}); console.log(JSON.stringify([[0, {risky}], [0.5, {risky}], [0.5, {safe}], [1, {risky}]].map(([c, x]) => guarded(x, {usual}, c))))"
    done = subprocess.run(["node", "-e", code], capture_output=True, text=True, timeout=60)
    assert done.returncode == 0, done.stderr
    assert json.loads(done.stdout) == [[1, 1], [-0.5, -0.5], [0.75, 0.25], [-2, -2]]
