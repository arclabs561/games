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


def test_tower_stops_at_first_loss_and_pairs_party(monkeypatch):
    import pokemon.generation_tower as module

    calls = []

    def fixture(deps, generation, seed, *, opponent=None):
        calls.append(opponent)
        return dict(
            teams=[[dict(species="Pikachu")], []],
            winner="p2" if len(calls) == 4 else "p1",
            capped=False,
        )

    monkeypatch.setattr(module, "run", fixture)
    result = module.tower(None, 3, 1, 10)
    assert result["wins"] == 2 and len(result["battles"]) == 3
    assert all(call["team"] == result["team"] for call in calls[1:])
    assert not result["completed"]
    with pytest.raises(ValueError):
        module.tower(None, 3, 1, 0)


@pytest.mark.skipif(not os.environ.get("SHOWDOWN_SIM"), reason="Requires pinned simulator")
def test_round_difficulty_and_legality():
    deps = Path(os.environ["SHOWDOWN_SIM"]).resolve().parents[2]
    team = run(deps, 3, 0)["teams"][0]
    for generation in range(1, 10):
        fixed = run(deps, generation, 0)["teams"][0]
        last = run(deps, generation, 41, opponent=dict(team=fixed, round=9))
        assert last["teams"][0] == fixed
        for mon in last["teams"][1]:
            assert min(mon["ivs"][k] for k in ("atk", "def", "spe", "spa", "spd")) >= 26
    assert len(team) == 3
