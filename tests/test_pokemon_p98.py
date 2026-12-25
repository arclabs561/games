"""Check P98 sampling, tie handling, scores and the budget independently."""

import random
from types import SimpleNamespace

import pytest

from pokemon import p98
from pokemon.p69_pool import Pool


def test_route_filter_also_invalidates_cached_egg_assignments():
    from functools import lru_cache

    pool = Pool.__new__(Pool)
    pool._cached_valid = lru_cache()(pool._valid)
    pool.moves = {}
    pool.options = {name: {"Tackle": [None]} for name in ("A", "B", "C")}
    pool.options["A"]["Gift"] = [
        dict(kind="egg", resource=None, stage="A", level=5, path=[("A", None, None)], start=None),
    ]
    team = [
        dict(species=name, moves=["Gift" if name == "A" else "Tackle"]) for name in pool.options
    ]
    assert pool.valid(team)
    p98.restrict_routes(pool)
    assert not pool.valid(team)
    assert pool.moves["A"] == ["Tackle"]


def test_tied_winners_can_be_new_or_old_and_are_reproducible():
    scores = {"0": [5, 2], "1": [1, 6], "2": [1, 0]}

    def winners():
        return [p98.choose([0, 1, 2], scores, random.Random(i)) for i in range(32)]

    assert set(winners()) == {0, 1}
    assert winners() == winners()


def test_selection_does_not_count_repeated_winners_as_extra_tickets():
    row: dict = dict(run=1, candidates=[{}], rounds=[dict(winner=i) for i in [0, 0, 1, 0]])
    ids = p98.entrants(SimpleNamespace(), row, p98.ROUNDS)
    assert ids == [0, 0, 1, 0]
    p98.record(row, ids, iter([[1], [1], [4], [1]]), "select")
    assert row["selection"]["winner"] == 1
    with pytest.raises(ValueError, match="Repeated winner"):
        p98.record(row, ids, iter([[1], [2], [4], [1]]), "select")
    assert p98.BUDGET == 18_240
