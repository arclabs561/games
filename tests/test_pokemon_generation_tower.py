import os
from pathlib import Path

import pytest

from pokemon.generation_tower import run


def test_invalid_inputs_fail_before_setup():
    with pytest.raises(ValueError):
        run(None, 10, 0)
    with pytest.raises(ValueError):
        run(None, 1, -1)


@pytest.mark.skipif(not os.environ.get("SHOWDOWN_SIM"), reason="Requires pinned simulator")
def test_all_generations_replay():
    deps = Path(os.environ["SHOWDOWN_SIM"]).resolve().parents[2]
    for generation in range(1, 10):
        a = run(deps, generation, 0)
        assert a == run(deps, generation, 0)
        assert a["winner"] in ("p1", "p2") and not a["capped"]
        assert all(len(team) == 3 for team in a["teams"])
        assert a["commands"] and a["limits"]
        if generation <= 2:
            for team in a["teams"]:
                for mon in team:
                    iv = mon["ivs"]
                    assert iv["spa"] == iv["spd"]
                    assert iv["hp"] == 2 * (
                        ((iv["atk"] // 2 & 1) << 3)
                        | ((iv["def"] // 2 & 1) << 2)
                        | ((iv["spe"] // 2 & 1) << 1)
                        | (iv["spa"] // 2 & 1)
                    )
