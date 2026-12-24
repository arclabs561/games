from itertools import permutations

import pytest

from pokemon.p53_report import read
from pokemon.p80 import FIELD
from pokemon.p81 import BUDGET, ORDERED, checkpoint, pick
from pokemon.p81_orders import HERE, variants


def test_fixed_builds_travel_with_every_slot():
    first = read(HERE / "results/p80.json")["teams"][0]
    trial = read(HERE / "results/p81-orders.json")
    assert variants(first) == trial["teams"] == [list(t) for t in permutations(first)]
    assert len(trial["scores"]) == 6
    assert all(len(r) == 256 for r in trial["scores"])
    assert sum(min(v + 1, 70) for r in trial["scores"] for v in r) == trial["games"]
    assert FIELD * 6 == ORDERED == 209 * 208 * 207
    assert BUDGET == 9418152


def test_promote_each_species_set_once_and_retain_tie_rules():
    scores = [[0, 8, 8, 0, 3, 1], [8] * 6, [0, 0, 0, 0, 0, 9]]
    assert pick(scores, [9, 7, 4], 3) == [(4, 5), (7, 0), (9, 1)]
    with pytest.raises(ValueError):
        pick([[0] * 5], [7], 1)


def test_reuse_only_complete_matched_scores(tmp_path):
    rows = [dict(games=7, caps=0, lengths=[6])]
    assert checkpoint(tmp_path, "block", "a", lambda: rows, 1, 1) == rows
    assert checkpoint(tmp_path, "block", "a", lambda: pytest.fail("replayed"), 1, 1) == rows
    with pytest.raises(ValueError):
        checkpoint(tmp_path, "block", "b", lambda: rows, 1, 1)
