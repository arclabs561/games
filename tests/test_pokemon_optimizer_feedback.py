import copy

import pytest

from pokemon.p46 import legal
from pokemon.p53 import practice, proposals, weights


def population():
    pool = [dict(species=f"species{i}", item="") for i in range(12)]
    teams = [[i, (i + 1) % 12, (i + 2) % 12] for i in range(6)]
    return pool, dict(
        teams=teams,
        order=[3, 1, 0, 2, 4, 5],
        matrix=[[i] * 6 for i in range(6)],
        edits=[],
        totals=[i * 6 for i in range(6)],
    )


@pytest.mark.parametrize("arm", ["uniform", "donor", "credit", "combined", "combined_rotate"])
def test_edits_preserve_elites_and_replace_one_legal_member(arm):
    pool, last = population()
    original = copy.deepcopy(last)
    new, edits, chances = proposals([last], pool, 7, 0, arm, 54)
    assert last == original
    assert new[:2] == [last["teams"][3], last["teams"][1]]
    assert len({tuple(t) for t in new}) == 6
    assert all(legal(t, pool) for t in new)
    assert chances == pytest.approx([1 / 3] * 3)
    for edit in edits:
        parent, child = new[edit["parent"]], new[edit["child"]]
        assert [j for j in range(3) if parent[j] != child[j]] == [edit["slot"]]
        if edit["used"]:
            original_parent = last["order"][edit["parent"]]
            target = edit["target"]
            donors = {
                m
                for j, team in enumerate(last["teams"])
                if last["matrix"][j][target] > last["matrix"][original_parent][target]
                for m in team
            }
            assert child[edit["slot"]] in donors
    assert proposals([last], pool, 7, 0, arm, 54) == (new, edits, chances)


def test_donor_falls_back_when_no_team_did_better():
    pool, last = population()
    last["matrix"] = [[0] * 6 for _ in range(6)]
    attempts = 0
    for i in range(20):
        new, edits, _ = proposals([last], pool, i, 0, "donor")
        attempts += sum(e["directed"] for e in edits)
        assert not any(e["used"] for e in edits)
        assert len({tuple(t) for t in new}) == 6
    assert attempts > 0


def test_delayed_credit_requires_next_round_and_tracks_retained_child():
    previous = dict(
        teams=[[0, 1, 2], [3, 4, 5], [0, 1, 6]],
        totals=[0, 0, 24],
        order=[2, 1, 0],
        edits=[dict(parent=0, child=2, slot=2)],
    )
    current = dict(teams=[[0, 1, 6], [3, 4, 5]], totals=[24, 0])
    assert weights([previous]) == pytest.approx([1 / 3] * 3)
    credited = weights([previous, current])
    assert sum(credited) == pytest.approx(1)
    assert credited[2] > credited[0] == credited[1]
    assert min(credited) >= 0.25 / 3
    current["totals"] = [0, 0]
    assert weights([previous, current])[2] < credited[2]


def test_practice_rotation_has_reproducible_unique_legal_panels():
    pool, _ = population()
    fixed, rotated = practice(pool, 7, 53), practice(pool, 7, 54)
    assert len(fixed) == 1
    assert len(rotated) == 8
    assert rotated == practice(pool, 7, 54)
    assert len({tuple(map(tuple, panel)) for panel in rotated}) > 1
    for panel in fixed + rotated:
        assert len(panel) == len({tuple(t) for t in panel}) == 6
        assert all(legal(t, pool) for t in panel)
