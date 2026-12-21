from itertools import permutations, product

import numpy as np
import pytest

from pokemon.scale_variables import WIDTH, discoveries, summarize, team_space


def test_space_matches_exhaustive_small_box():
    weights = [1, 2, 3, 1]
    for count in (0, 1, 2, 5):
        total = 0
        for a, b, c in permutations(weights, 3):
            for items in product(range(count + 1), repeat=3):
                used = [i for i in items if i]
                if len(used) == len(set(used)):
                    total += a * b * c * 2
        assert team_space(weights, count, 2) == total


def test_identical_ev_builds_collapse_but_order_and_policy_matter():
    raw = np.zeros((2, WIDTH), dtype=np.uint8)
    teams = raw[:, : 64 * 13].reshape(2, 64, 13)
    teams[:, :, 4] = 1
    teams[:, :, 8] = 2
    teams[0, 0, 1] = 1
    teams[1, 0, 12] = 1
    teams[1, 1, 0] = 1
    teams[1, 1, 4] = 0
    domain = (np.zeros((3, 8), dtype=int), np.array([[True, False, False, False, False]] * 3))
    stats, counts, seen, possible = summarize(raw, domain)
    assert stats["coverage"]["Training"] == [4, 24]
    assert stats["coverage"]["EV allocation"] == [3, 3]
    assert stats["coverage"]["Raw member"] == [4, 144]
    assert stats["coverage"]["Realized member"] == [3, 18]
    assert stats["coverage"]["Complete team"] == [3, 4080]
    assert stats["curves"]["Player"] == [3, 6]
    assert counts["Position"][0].tolist() == [127, 1, 0]
    assert seen.tolist() == [1] * 3 and possible.tolist() == [6] * 3
    teams[1, 0, 3] = 1
    with pytest.raises(ValueError, match="Ineligible"):
        summarize(raw, domain)


def test_unique_keys_appear_once_and_never_seen_do_not_count():
    assert discoveries(np.array([1, 1, 2, 1, 3, 2]), 6, 2) == [1, 2, 3]


def test_duplicate_held_items_rejected():
    raw = np.zeros((1, WIDTH), dtype=np.uint8)
    raw[0, 2] = raw[0, 6] = 1
    with pytest.raises(ValueError, match="Duplicate held"):
        summarize(raw, (np.zeros((3, 8), dtype=int), np.ones((3, 5), dtype=bool)))
