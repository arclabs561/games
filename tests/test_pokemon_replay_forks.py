import json
import os
from pathlib import Path

import pytest

from pokemon.replay_forks import inputs, paired, run


def test_input_and_pairing():
    game = dict(team=[], rival=[], seed="x", aiSeed=1)
    assert inputs(game) == [game]
    assert inputs(dict(facilities={"tower": dict(games=[dict(inputs=game)])})) == [game]
    with pytest.raises(ValueError):
        inputs(dict(game, facility="arena"))
    base = dict(commands=[["move 1", "move 2"], ["switch 2", None]])
    paired(base, dict(commands=[["move 1", "move 2"], ["switch 3", None]]), 1, "switch 3")
    with pytest.raises(ValueError):
        paired(base, dict(commands=[["move 2", "move 2"], ["switch 3", None]]), 1, "switch 3")


@pytest.mark.skipif(not os.getenv("SHOWDOWN_SIM"), reason="Requires pinned dependencies")
def test_actual_opening_branches(tmp_path, monkeypatch):
    from pokemon.emerald_probe import schedule
    from pokemon.emerald_streak import Streak

    deps = Path(os.environ["SHOWDOWN_SIM"]).resolve().parents[2]
    team = json.loads(Path("pokemon/results/p42.json").read_bytes())["team"]
    game = dict(
        schedule(Streak(deps / "pokeemerald"), "P42-test-0", 1)[0], team=team, frontier=True
    )
    import pokemon.replay_forks as module

    launches = []
    original = module.subprocess.Popen

    def counted(*args, **kwargs):
        launches.append(args)
        return original(*args, **kwargs)

    progress = []
    monkeypatch.setattr(module.subprocess, "Popen", counted)
    result = run(deps, [game], tmp_path / "forks", workers=1, seconds=60, progress=progress.append)
    # Dependency checks also launch Git. Exactly two simulator workers suffice.
    assert sum(str(args[0][0]) == "node" for args in launches) == 2
    assert len(progress) == 1 and progress[0]["index"] == 0
    assert result["branches"] >= 6
    row = json.loads((tmp_path / "forks/game-0.json").read_bytes())
    assert {b["choice"] for b in row["branches"] if b["at"] == 0} == {
        "move 1",
        "move 2",
        "move 3",
        "move 4",
        "switch 2",
        "switch 3",
    }
    for branch in row["branches"]:
        replay = json.loads((tmp_path / "forks" / branch["replay"]).read_bytes())
        assert replay["log"] and replay["commands"][branch["at"]][0] == branch["choice"]
