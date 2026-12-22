import subprocess
from itertools import product
from pathlib import Path

import pytest

from pokemon.emerald_builds import options
from pokemon.emerald_probe import LEADS, WORKER, paired, play_streak, roster, schedule, select
from pokemon.emerald_streak import Streak
from pokemon.overnight import Box, ask

ROOT = Path("/tmp/frontier-pret")
SIM = Path("/tmp/p3-dome/pokemon-showdown/dist/sim")


def test_exact_pruning_and_earliest_tie():
    for counts in product(range(17), repeat=3):
        teams = [[1] * n + [0] * (16 - n) for n in counts]
        winner, records = select(teams, 16, lambda t, i, n: t[i : i + n])
        assert winner == counts.index(max(counts))
        assert records[winner]["games"] == 16
        assert all(r["upper"] <= max(counts) for r in records)
    assert records[1]["games"] == 0


def test_streak_ends_on_first_loss_and_pairing():
    calls = []

    def play(t, i, n):
        calls.append(i)
        return [i != 3]

    assert play_streak([], range(70), play) == 3
    assert calls == [0, 1, 2, 3]
    assert paired([35] * 20, [70] * 20)["interval"] == [0.5, 0.5]


@pytest.mark.skipif(not (SIM.exists() and ROOT.exists()), reason="Pinned sources unavailable")
def test_streak_uses_base_pp_and_replays_both_brains():
    tower = Streak(ROOT)
    box = Box(ROOT)
    panels = schedule(tower, "P14-compatibility", 70, True)
    assert panels == schedule(tower, "P14-compatibility", 70, True)
    with subprocess.Popen(
        ["node", str(WORKER), str(SIM)], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True
    ) as p:
        teams = [roster(box, n, b) for n in LEADS for b in [None, *options(ROOT, n)]]
        assert ask(p, dict(check=teams)) == len(teams)
        requests = [dict(**panels[i], team=team, trace=True) for team in teams for i in (0, 34, 69)]
        actual = ask(p, dict(games=requests))
        assert [(r["winner"], r["commands"]) for r in actual] == [
            (r["winner"], r["commands"]) for r in ask(p, dict(games=requests))
        ]
        assert actual[0]["pp"][0][0] == [15, 20, 25, 25]
        assert all(not r["capped"] and r["turn"] > 0 for r in actual)
