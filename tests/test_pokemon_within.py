"""With `within`, both parents of a team have the same six Pokémon. In twelve recorded runs a parent with a rare line-up mated with another line-up in 78% of its births, and 28% of its
children kept its six, so no new line-up could last, however good it was."""

import numpy as np
import pytest

from pokemon.evolve import battles, birth, entities

NEEDS = pytest.mark.skipif(
    not (battles.DEPS / "showdown/dist/sim").is_dir(), reason="Requires frontier-setup"
)


def living(kinds: str) -> tuple[list[dict], dict, dict]:
    some = [dict(id=i, died=None) for i in range(len(kinds))]
    return some, {i: 0.0 for i in range(len(kinds))}, dict(enumerate(kinds))


def test_both_parents_of_a_team_have_one_line_up():
    some, even, kinds = living("aaaaaaab")
    mates = birth.Mates(np.random.default_rng(0), some, (even, even), 4.0, kinds=kinds)
    pairs = [mates.two()[1] for _ in range(400)]
    assert all(kinds[a] == kinds[b] for a, b in pairs)
    # One that has nobody of its kind is not left out. It has a child alone.
    assert {p for p in pairs if 7 in p} == {(7, 7)}
    assert all(a != b for a, b in pairs if a != 7)


def test_a_rare_line_up_has_as_many_children_as_its_strength_earns():
    some, even, kinds = living("aaaaaaab")
    mates = birth.Mates(np.random.default_rng(1), some, (even, even), 4.0, kinds=kinds)
    first = [mates.two()[1][0] for _ in range(4000)]
    # Eight that are level: each is the first parent in one of eight births, 125 of 1000, give or take 5.
    assert 0.10 < first.count(7) / 4000 < 0.15


def test_players_still_mate_with_anyone():
    some, even, kinds = living("aaaabbbb")
    mates = birth.Mates(np.random.default_rng(2), some, (even, even), 4.0, kinds=kinds)
    assert any(kinds[a] != kinds[b] for a, b in (mates.two()[0] for _ in range(50)))


def test_a_mate_is_found_though_only_the_best_can_be_first():
    # `most` keeps the good and different ones, so the second of a kind is often not among them.
    some, _, kinds = living("aaaabb")
    good = {0: 3.0, 1: 2.0, 2: 1.0, 3: 0.0, 4: 2.5, 5: 2.0}
    near = np.array([[1.0 if kinds[i] == kinds[j] else 0.0 for i in range(6)] for j in range(6)])
    mates = birth.Mates(np.random.default_rng(3), some, (good, good), 4.0, (near, near), most=2, kinds=kinds)  # fmt: skip
    pairs = [mates.two()[1] for _ in range(200)]
    assert {a for a, _ in pairs} <= {0, 4} and all(
        a != b and kinds[a] == kinds[b] for a, b in pairs
    )


def test_without_it_the_same_numbers_are_drawn_as_before():
    some, even, _ = living("aaaaaaab")
    a, b = (birth.Mates(np.random.default_rng(4), some, (even, even), 4.0, **k) for k in ({}, {"kinds": None}))  # fmt: skip
    drawn = [a.two() for _ in range(100)]
    assert drawn == [b.two() for _ in range(100)] and any(7 in t and t != (7, 7) for _, t in drawn)


@NEEDS
def test_a_child_of_one_team_parent_always_changes(tmp_path):
    w = entities.World(tmp_path, 1, 5, size=4)
    x, y = (dict(id=i, teams={}, tree=[]) for i in range(2))
    plans = [w.breeder.plan([x, y], (0, 0), (1, 1), 0, dict(birth.SETTINGS), still=True) for _ in range(200)]  # fmt: skip
    assert all(p["outside"] for p in plans)
    mated = [w.breeder.plan([x, y], (0, 0), (0, 1), 0, dict(birth.SETTINGS), still=True) for _ in range(200)]  # fmt: skip
    assert not all(p["outside"] for p in mated)


@NEEDS
def test_a_whole_run_mates_within_line_ups(tmp_path):
    w = entities.run(tmp_path / "run", 3, 2, generations=2, size=6, cups=1, within=1)
    kind = {e["id"]: entities.line_up(e) for e in w.all}
    teams = [e["team_parents"] for e in w.all if e["team_parents"]]
    assert teams and all(len({kind[i] for i in p}) == 1 for p in teams)
    assert w.record.settings["within"] == 1
