"""The board is the sampling unit, including when its words appear together."""

import json
from collections import Counter
from fractions import Fraction
from itertools import product

from boggle.unseen import HERE, estimates, frozen_test, notebook_report


def test_singletons_are_exact_leave_one_board_out_discoveries():
    # Two words always co-occur. The identity does not require independent words.
    options = (frozenset(), frozenset({"eat", "tea"}), frozenset({"ate"}))
    for boards in product(options, repeat=4):
        counts = Counter(w for b in boards for w in b)
        omitted = sum(
            len(b - set().union(*(boards[:i] + boards[i + 1 :]))) for i, b in enumerate(boards)
        )
        assert estimates(counts, 4)[0] == omitted / 4


def test_same_appearance_rate_can_hide_different_chances_of_a_new_board():
    frozen = Counter({"old": 2})
    spread = frozen_test(frozen, [{"x"}, {"y"}, {"old"}, {"old"}])
    together = frozen_test(frozen, [{"x", "y"}, {"old"}, {"old"}, {"old"}])
    assert spread["mean_new"] == together["mean_new"] == 0.5
    assert (spread["boards_with_new"], together["boards_with_new"]) == (2, 1)
    repeated = frozen_test(frozen, [{"x"}, {"x"}, {"x"}, {"old"}])
    assert (repeated["unseen_appearances"], repeated["distinct_new"]) == (3, 1)


def test_good_turing_is_unbiased_for_one_fewer_training_board():
    # Four equiprobable possible boards. Correlated words are allowed.
    options = (frozenset(), frozenset({"a", "b"}), frozenset({"a"}), frozenset({"c"}))
    predictions = (
        sum(
            Fraction(sum(c == 1 for c in Counter(w for b in sample for w in b).values()), 3)
            for sample in product(options, repeat=3)
        )
        / 4**3
    )
    discoveries = sum(len(c - (a | b)) for a, b, c in product(options, repeat=3)) / 4**3
    assert predictions == discoveries


def test_chao_estimate_is_not_a_guaranteed_bound_for_each_sample():
    # The entire universe is two words, each on its own board. Both observed.
    assert estimates(Counter({"a": 1, "b": 1}), 2)[1] == 0.5
    # Drawing the first board twice instead leaves one real word unseen.
    assert estimates(Counter({"a": 2}), 2)[1] == 0


def test_notebook_record_reproduces_actual_boards():
    actual = json.loads(json.dumps(notebook_report()))
    record = json.loads((HERE / "results/unseen-notebook.json").read_text())
    assert actual == record
    heldout = record["heldout"]
    hist = {int(n): count for n, count in heldout["histogram"].items()}
    assert sum(hist.values()) == 1000
    assert sum(n * count for n, count in hist.items()) == heldout["unseen_appearances"]
    assert 1000 - hist[0] == heldout["boards_with_new"]
    assert heldout["distinct_new"] <= heldout["unseen_appearances"]
