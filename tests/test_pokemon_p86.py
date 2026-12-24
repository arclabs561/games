import json
from itertools import combinations

import pytest

from pokemon import p86
from pokemon.scale_review import order_examples


def test_rebuild_and_independent_check_of_disjoint_teams():
    result = p86.analyze()
    assert result == json.loads((p86.RESULTS / "p86.json").read_bytes())
    tower = result["tower"]
    teams = list(map(set, tower["teams"]))
    assert not any(len(a | b | c) == 9 for a, b, c in combinations(teams, 3))
    assert len(tower["group"]) == 2
    assert tower["group"][-1] == min(
        j for i, j in combinations(range(len(teams)), 2) if teams[i].isdisjoint(teams[j])
    )
    assert all(set(tower["bands"][2]["pairs"][0]) & t for t in teams)


def test_best_group_can_skip_top_and_keep_ties():
    assert p86.best_group(["ABC", "ADE", "BFG", "CHI", "JKL", "MNO"]) == [1, 2, 3, 4, 5]
    data = dict(
        teams=[[{"species": k} for k in t] for t in ["ABC", "CDE", "DEF"]],
        scores=[[5, 1], [3, 3], [1, 1]],
    )
    tower = p86.field(data)
    assert tower["bands"][0]["entries"] == 2
    assert tower["best"]["C"] == [0, 1]


def test_strength_model_has_both_extremes_and_no_signal_case():
    assert p86.matchup([[0.5, 0.75, 1], [0.25, 0.5, 0.75], [0, 0.25, 0.5]])["residual"] == 0
    assert p86.matchup([[0.5, 1, 0], [0, 0.5, 1], [1, 0, 0.5]])["residual"] == 1
    assert p86.matchup([[0.5]])["residual"] is None
    with pytest.raises(ValueError):
        p86.matchup([[0.5, 0.7], [0.5, 0.5]])


def test_guide_and_order_examples():
    guide = p86.guide()
    questions = [q for group in guide["groups"] for q in group["questions"]]
    assert len({q["q"] for q in questions}) == len(questions) == 71
    assert all(q["a"] and q["source"] for q in questions)
    for rows in order_examples():
        a, b, c = rows[0]["order"]
        assert rows[5]["order"] == [c, b, a]
        assert rows[1]["order"] == [a, c, b]
        assert len({tuple(row["order"]) for row in rows}) == 6
