"""Programs can choose by lot, in battles that can be played again, and nobody foresees what the other draws."""

import json
import subprocess
from pathlib import Path

import numpy as np
import pytest

from pokemon.evolve import arena, battles

SIM = battles.DEPS / "showdown/dist/sim"


@pytest.mark.skipif(
    not SIM.exists() or not arena.HUMANS.is_file(),
    reason="needs the built simulator and the human teams",
)
def test_programs_draw_lots_that_can_be_repeated_and_not_foreseen(tmp_path):
    teams = arena.human_teams("training", rules="gen3ou")
    games = [
        dict(rules="gen3ou", team=teams[k], rival=teams[k + 12], seed=[k, 2, 3, 4])
        for k in range(12)
    ]
    (tmp_path / "games.json").write_text(json.dumps(games))
    done = subprocess.run(
        ["node", Path(__file__).with_name("pokemon_luck.js"), SIM, tmp_path, tmp_path / "games.json"],
        capture_output=True, text=True, timeout=120,
    )  # fmt: skip
    assert done.returncode == 0, done.stderr
    out = json.loads(done.stdout)
    for first, again, other in out["plays"]:
        assert first == again
        assert first["did"] != other["did"]
    # Each side has draws of its own, spread evenly from 0 up to 1, and one draw does not tell the next.
    drew = [np.array(side) for first, *_ in out["plays"] for side in first["drew"]]
    every = np.concatenate(drew)
    assert len(every) > 500 and every.min() >= 0 and every.max() < 1
    share = np.histogram(every, 10, (0, 1))[0] / len(every)
    assert abs(share - 0.1).max() < 4 * (0.09 / len(every)) ** 0.5
    ours, theirs = (np.concatenate([p[0]["drew"][i][:15] for p in out["plays"]]) for i in (0, 1))
    n = min(map(len, (ours, theirs)))
    assert abs(np.corrcoef(ours[:n], theirs[:n])[0, 1]) < 4 / n**0.5
    now, then = (np.concatenate([d[k : len(d) - 1 + k] for d in drew]) for k in (0, 1))
    assert abs(np.corrcoef(now, then)[0, 1]) < 4 / len(now) ** 0.5
    assert out["told"] and "Not visible" in out["told"]
    # In every copy of a look ahead the opponent draws anew, and never as in the real battle.
    assert len(set(out["copies"])) == 4 and out["real"] not in out["copies"]
