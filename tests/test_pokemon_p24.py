import random
from pathlib import Path

import pytest

from pokemon.p18_builds import Builds
from pokemon.p24 import generate, key, ranking, starting_teams, summarize

SIM = Path("/tmp/p3-dome/pokemon-showdown/dist/sim")


def test_protected_incumbent_and_paired_margin():
    assert ranking(random.Random(0), [[70, 70], [34, 34], [35, 33]]) == [2, 1]
    s = summarize([[k] * 128 for k in range(6)], 2)
    assert s["primary"]["interval"] == [2, 2] and s["primary"]["longer"] == 128
    assert s["aggregate"]["difference"] == 3


@pytest.mark.skipif(not SIM.exists(), reason="Showdown required")
def test_lineup_edits_preserve_reference():
    ref, donors = starting_teams()
    original = key(ref)
    with Builds(SIM, 100) as box:
        pop = generate(random.Random(2001), box, [ref, *donors], donors)
        assert len(set(map(key, pop))) == 16
        assert key(pop[0]) == original == key(ref)
        assert all(box.valid(pop))


@pytest.mark.skipif(
    not SIM.exists() or not Path("/tmp/frontier-pret").exists(), reason="simulation inputs"
)
def test_imprison_resubmits_only_disabled_side():
    import json
    import subprocess

    from pokemon.emerald_probe import WORKER
    from pokemon.p20 import ladder
    from pokemon.p20_tower import Tower

    team = starting_teams()[0]
    team[0] = dict(
        species="Solrock",
        level=100,
        ability="Levitate",
        nature="Quiet",
        gender="N",
        item="Sitrus Berry",
        moves=["Confusion", "Fire Spin", "Light Screen", "Sandstorm"],
        evs=dict(hp=255, spd=255),
        ivs=dict(hp=5, atk=0, def_=29, spa=27, spd=4, spe=8),
        happiness=255,
    )
    team[0]["ivs"]["def"] = team[0]["ivs"].pop("def_")
    game = ladder(Tower(Path("/tmp/frontier-pret"), 100), 5, prefix="P24-train-2-3")[5]
    request = dict(games=[dict(game, team=team, ladder=True, trace=True)])
    result = json.loads(
        subprocess.check_output(
            ["node", str(WORKER), str(SIM)], input=json.dumps(request) + "\n", text=True
        )
    )[0]
    assert any("|Imprison|" in line for line in result["log"])
    assert result["commands"][1] in [
        ["move 2", "move 3"],
        ["move 4", "move 3"],
        ["switch 2", "move 3"],
        ["switch 3", "move 3"],
    ]
