import json

import numpy as np
import pytest

from pokemon.search_design import METHODS, RESULTS, SIZE, World, fit, knockout, matchups, search


def test_knockout_plays_31_battles_and_counts_rounds():
    rng = np.random.default_rng(1)
    world, log = World(rng, 1.9), []
    depth = knockout(world, rng, world.draw(rng, SIZE), log)
    assert sum(len(won) for _, _, won in log) == METHODS["knockout"] == 31
    assert sorted(depth) == [0] * 16 + [1] * 8 + [2] * 4 + [3] * 2 + [4, 5]


def test_chances_are_fair_and_cycles_do_not_change_overall_strength():
    world = World(np.random.default_rng(2), 1.9)
    a, b = world.strong[:40], world.strong[40:]
    assert world.beats(a, b) + world.beats(b, a) == pytest.approx(np.ones(40))
    assert world.beats(a, a) == pytest.approx(np.full(40, 0.5))


def test_member_scores_recover_the_better_members():
    rng = np.random.default_rng(3)
    world = World(rng, 0.0)
    a, b = world.draw(rng, 6000), world.draw(rng, 6000)
    w, _ = fit(world.n, [(a, b, world.play(rng, a, b))])
    assert np.corrcoef(w, world.member)[0, 1] > 0.9


def test_every_method_names_a_legal_team():
    for method in METHODS:
        rng = np.random.default_rng(4)
        for team in search(method, World(rng, 1.9), rng, 160):
            assert len(set(team.tolist())) == 3


def test_note_matches_the_recorded_run():
    data = json.loads((RESULTS / "search-design.json").read_text())
    assert data["p48"] == matchups()
    note = (RESULTS / "search-design.md").read_text()
    for row in data["rows"][:6]:
        p = row["playoff"]
        cells = [p[m] for m in ("knockout", "four_knockouts", "members", "mixed", "random")]
        assert f"| {row['battles']:,} | " + " | ".join(f"{x:.1f}" for x in cells) + " |" in note
