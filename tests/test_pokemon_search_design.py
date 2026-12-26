import json

import numpy as np
import pytest

from pokemon.search_design import (
    METHODS,
    RESULTS,
    SIZE,
    World,
    breed,
    by_members,
    fit,
    knockout,
    matchups,
    search,
)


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


def test_a_new_build_starts_from_its_relatives():
    # Member 0 beats members 1 and 2 nearly always. Member 3 never plays.
    a, b = np.array([[0, 4, 5]] * 200), np.array([[1, 2, 6]] * 200)
    log = [(a, b, np.arange(200) % 10 > 0)]
    alone, _ = fit(7, log)
    related, cov = fit(7, log, kin=np.array([0, 1, 2, 0, 3, 4, 5]))
    assert alone[3] == pytest.approx(0)
    assert 0.5 * related[0] < related[3] < related[0]
    # It is still less certain than the build that played.
    assert cov[3, 3] > cov[0, 0]
    # When every species has one build, nothing changes.
    np.testing.assert_array_equal(alone, fit(7, log, kin=np.arange(7))[0])


def test_no_team_has_two_builds_of_one_species():
    rng = np.random.default_rng(5)
    world, log = World(rng, 1.9), []
    teams = world.draw(rng, SIZE)
    # Members 40 to 99 are more builds of the first four species.
    world.kin = np.r_[np.arange(40), np.arange(60) % 4]
    teams = np.array([t for t in world.draw(rng, 400) if len(set(world.kin[t])) == 3][:SIZE])
    for _ in range(5):
        score = knockout(world, rng, teams, log)
        teams = breed(world, rng, teams, score)
        rated = by_members(world, rng, log, 12)
        for t in (*teams, *rated):
            assert len(set(world.kin[t])) == 3
    # The other builds do get used.
    assert (teams >= 40).any()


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
