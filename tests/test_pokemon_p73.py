"""Width comparison keeps action order and budgets explicit."""

from pokemon.p73 import cached, exact, learning


def test_cache_preserves_move_order():
    a = [{"species": "X", "moves": ["A", "B"]}]
    b = [{"moves": ["B", "A"], "species": "X"}]
    assert exact(a) != exact(b)
    reference = {"builds": [{"team": a, "rank": [1, 2]}], "test": {"0": [3]}}
    assert cached(reference, "screen") == {exact(a): [1, 2]}
    assert exact(b) not in cached(reference, "test")


def test_learning_uses_unique_births_and_screen_only():
    row = {
        "builds": [{"rank": [i, i]} for i in range(61)],
        "populations": {
            "evolved": [[0, 1, 2, 3]] + [[0, *range(i, i + 3)] for i in range(4, 61, 3)]
        },
    }
    assert learning(row) == {"16": 15, "31": 30, "46": 45, "61": 60}


def test_narrow_population_has_sixty_one_distinct_candidates():
    import json
    from copy import deepcopy
    from pathlib import Path

    from pokemon.p69_analysis import identity
    from pokemon.p73 import NarrowRefinement

    preset = json.loads(Path("pokemon/results/p71.json").read_text())["rows"][0]["builds"][0]

    class Deterministic(NarrowRefinement):
        def fresh(self, r, builds, parents, seen):
            child = deepcopy(builds[0])
            child["team"][0]["happiness"] = len(builds)
            child.update(parents=parents, op="test", slot=0, inherited=None)
            assert identity(child["team"]) not in seen
            seen.add(identity(child["team"]))
            return child

    sampler = Deterministic.__new__(Deterministic)
    row: dict = dict(i=0, builds=[deepcopy(preset)])
    for stage in range(20):
        ids = sampler.populate(row, stage)
        for i in ids:
            row["builds"][i]["rank"] = [i, i]
        assert len(row["populations"]["evolved"][-1]) == 4
        assert set(row["populations"]) == {"evolved"}
    assert len(row["builds"]) == 61
    assert len({identity(b["team"]) for b in row["builds"]}) == 61


def test_cache_audit_rejects_changed_scores_and_double_counted_battles():
    import pytest

    from pokemon.p73_analysis import check_panel

    team = [{"moves": ["Surf"]}]
    row: dict = dict(
        builds=[dict(team=team, rank=[2, 5])],
        counts={"round-0": dict(starts=0, reused_starts=2, games=0, caps=0)},
    )
    check_panel(row, "round-0", [0], {exact(team): [2, 5]}, 2)
    with pytest.raises(ValueError, match="Cached outcomes"):
        check_panel(row, "round-0", [0], {exact(team): [5, 2]}, 2)
    row["counts"]["round-0"]["games"] = 9
    with pytest.raises(ValueError, match="Panel accounting"):
        check_panel(row, "round-0", [0], {exact(team): [2, 5]}, 2)


def test_transfer_tracks_selected_build_and_excludes_presets():
    from pokemon.p73_analysis import transfer

    row: dict = dict(
        winners={"evolved": 1},
        builds=[{"rank": [1, 1]}, {"rank": [2, 4]}, {"rank": [70, 70]}],
        select={"0": [2] * 3, "1": [3] * 3},
        test={"0": [4] * 12, "1": [3] * 12},
    )
    stats = transfer([row, dict(row, winners={"evolved": 0})])
    assert stats["changed"] == stats["worse"] == 1
    assert stats["stage_gains"] == [2, 1, -1]
    assert stats["screen_test_correlation"] is None
