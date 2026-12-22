import random
from contextlib import ExitStack
from pathlib import Path

import pytest

from pokemon.p12_diagnostics import summarize
from pokemon.p12_panel import TowerPanel
from pokemon.p12_run import CAP, Grid, evaluate, rerank, summary
from pokemon.p12_sampling import FairBox
from pokemon.p12_search import ARMS, Population, race
from pokemon.scale_bench import Fleet

ROOT = Path("/tmp/frontier-pret")
SIM = Path("/tmp/p3-dome/pokemon-showdown/dist/sim")


@pytest.mark.skipif(not ROOT.exists(), reason="Requires pinned Emerald")
def test_two_rounds_with_ties_and_arm_isolation():
    box = FairBox(ROOT)
    pops = {a: Population() for a in ARMS}

    def tied(teams, start, n):
        return [[[0, False, ""]] * n for _ in teams]

    one = race(box, pops, "P12-fixture-1", tied)
    assert one["guided"] == one["evolution"] == one["random"]
    two = race(box, pops, "P12-fixture-2", tied)
    assert [r["team"] for r in two["guided"]["proposals"]] == [
        r["team"] for r in two["evolution"]["proposals"]
    ]
    assert [len(p.history) for p in pops.values()] == [0, 0, 128]
    for a, data in two.items():
        rows = data["proposals"]
        evaluated = [r for r in rows if r["status"] == "evaluated"]
        assert len(evaluated) == 64
        assert sum(r["games"] for r in rows if r["status"] == "evaluated") == 4096
        assert sum(r["survived"] for r in rows) == 32
        assert rows[data["winner"]]["tie"] == 0
        assert all(box.probability(r["team"]) > 0 for r in evaluated)
        assert all(r["team"][3] == "damage" for r in evaluated)
        if a != "random":
            assert len([r for r in evaluated if r["origin"] == "protected"]) == 8
            assert sum(r["status"] == "screened" for r in rows) == 72
            assert sum(r["admission"] for r in rows) == pytest.approx(64)
        else:
            assert all(r["origin"] == "independent" for r in rows)
    d = summarize([dict(phase="selection", panel=[], arms=two)])
    assert d["arms"]["guided"]["evaluated_teams"] == 64
    assert CAP == 3 * 5 * (4096 * 20 + 256 * 20 + 1024)


@pytest.mark.skipif(
    not ROOT.exists() or not SIM.exists(), reason="Requires pinned engine and Emerald"
)
def test_shared_grid_matches_direct_simulator():
    rng = random.Random("P12-fixture-smoke")
    box = FairBox(ROOT)
    opponents = TowerPanel(ROOT)
    teams = [box.draw(rng) for _ in range(2)]
    sample = [opponents.draw(rng) for _ in range(8)]
    with ExitStack() as stack:
        fleet = Fleet(SIM, box, [], 1, stack)
        grid = Grid(fleet, sample, "P12-fixture")
        repeated = [*teams, teams[0]]
        got = grid.play(repeated, 0, 8)
        reference, _ = fleet.play(repeated, list(range(8)), "P12-fixture-round-0", "static")
        assert got == reference
        assert grid.logical == 24 and grid.actual == 16
        assert len(got[0]) == 8
        picked = rerank(grid, {a: teams for a in ARMS})
        scores = evaluate(grid, picked)
        assert len(set(picked.values())) == 1
        assert len({r["wins"] for r in scores.values()}) == 1


def test_paired_summary_uses_seeds():
    sample = [{a: dict(wins=w) for a, w in zip(ARMS, (0, 60, 76), strict=True)}] * 5
    result = summary(sample)
    assert result["interval"] == [16 / 1024] * 2
    assert result["mean"] == 16 / 1024
