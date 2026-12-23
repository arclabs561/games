import random

import pytest

from pokemon.p69_builds import STATS, key, training


def test_training_explores_untrained_partial_full_and_off_target():
    rng = random.Random(6950)
    sets = [training(rng) for _ in range(2000)]
    assert all(
        tuple(e) == STATS
        and min(e.values()) >= 0
        and max(e.values()) <= 255
        and sum(e.values()) <= 510
        for e in sets
    )
    totals = {sum(e.values()) for e in sets}
    assert {0, 510} <= totals and len(totals) > 300
    assert all(max(e[s] for e in sets) >= 252 and min(e[s] for e in sets) == 0 for s in STATS)


def test_no_new_build_by_reordering_moves():
    assert key([{"moves": ["A", "B"]}]) == key([{"moves": ["B", "A"]}])
    assert key([{"moves": ["C", "B"]}]) != key([{"moves": ["B", "A"]}])


def test_tower_batch_matches_command_by_command_path():
    import subprocess

    from pokemon.emerald_probe import schedule
    from pokemon.emerald_streak import Streak
    from pokemon.overnight import HERE, ask
    from pokemon.p20 import streak
    from pokemon.p53_report import read
    from tests.frontier_paths import EMERALD_ROOT, SHOWDOWN_ROOT

    if not EMERALD_ROOT.exists() or not SHOWDOWN_ROOT.exists():
        pytest.skip("Requires pinned engine and Tower sources")
    team = read(HERE / "results/p67.json")["teams"][0]["team"]
    panel = schedule(Streak(EMERALD_ROOT), "batch-regression", 70, True)
    with subprocess.Popen(
        ["node", str(HERE / "emerald_worker.js"), str(SHOWDOWN_ROOT), str(EMERALD_ROOT)],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        text=True,
    ) as proc:
        result = ask(proc, dict(team=team, streak=panel))
        assert ask(proc, dict(schedules=[panel])) == 1
        assert ask(proc, dict(evaluateTeams=[team])) == [
            dict(lengths=[streak(result)], games=len(result), caps=sum(x["capped"] for x in result))
        ]
