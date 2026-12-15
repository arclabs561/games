"""Classes of solvable multisets of nuts (drive_ya_nuts/multisets.py): two methods and brute force."""

import json
import random
from itertools import combinations_with_replacement, permutations

import numpy as np
import pytest

from drive_ya_nuts import multisets as ms
from drive_ya_nuts.classes import action, count_rings, renamings
from drive_ya_nuts.exact import all_orders, canonical, exact_distribution


def physical_rings(nuts):
    """Try distinct circular layouts, ignoring the identities of identical copies."""
    found = 0
    for center, *rim in set(permutations(nuts)):
        turns = [piece.index(label) for piece, label in zip(rim, center, strict=True)]
        if all(
            rim[i - 1][turns[i - 1] - 1] == rim[i][(turns[i] + 1) % len(center)]
            for i in range(len(center))
        ):
            found += 1
    return found


@pytest.mark.parametrize("n", [4, 5])
def test_solution_and_mirror_counts_for_every_small_class(n):
    keys, rings = ms.direct(n)
    orders = all_orders(n)
    solutions = ms.class_solutions(n, keys, rings, chunk=19)
    mirrors = ms.mirror_indices(n, keys, chunk=23)
    gs = [action(g, n) for g in renamings(n)]
    for i, key in enumerate(keys):
        nuts = [orders[j] for j in ms.unpack(int(key), n + 1)]
        assert physical_rings(nuts) == solutions[i] == ms.unmarked_solutions(nuts, n)
        reverse = [orders.index(canonical(nut[::-1])) for nut in nuts]
        least = min(sorted(g[j] for j in reverse) for g in gs)
        assert ms.unpack(int(keys[mirrors[i]]), n + 1) == least
    listing = ms.listing_counts(n, keys, rings)
    other = ms.burnside(n, exact_distribution(n))
    assert listing["classes_by_solutions"] == other["classes_by_solutions"]


def test_four_sides_by_brute_force():
    assert ms.brute_force(4) == 1
    keys, _ = ms.direct(4)
    assert len(keys) == 1
    assert ms.burnside(4, exact_distribution(4))["classes"] == 1


def test_five_sides_two_methods_agree():
    keys, _ = ms.direct(5)
    distinct = exact_distribution(5)
    assert ms.burnside(5, distinct)["classes"] == len(keys) == 276  # brute force: 276 (60 s)


def test_five_sides_random_multisets_against_the_keys():
    # A multiset is solvable exactly when its class key is among the listed keys.
    n = 5
    keys, _ = ms.direct(n)
    listed = set(keys.tolist())
    orders = all_orders(n)
    p = ms.to_c0(n)
    rng = random.Random(0)
    solvable = 0
    for _ in range(3000):
        m = sorted(rng.choices(range(len(orders)), k=n + 1))
        key = int(ms.least_keys(np.array([m], np.uint8), p)[0])
        is_solvable = count_rings([orders[j] for j in m], n) > 0
        assert (key in listed) == is_solvable, m
        solvable += is_solvable
    assert solvable > 30


def test_least_key_is_a_class_invariant():
    n = 5
    orders = all_orders(n)
    p = ms.to_c0(n)
    gs = [action(g, n) for g in renamings(n)]
    rng = random.Random(1)
    for _ in range(50):
        m = sorted(rng.choices(range(len(orders)), k=n + 1))
        keys = {int(ms.least_keys(np.array([sorted(g[j] for j in m)], np.uint8), p)[0]) for g in gs}
        assert len(keys) == 1


def test_fixed_multisets_by_hand():
    # A permutation of 4 items with cycles (0)(1 2)(3): multisets of size 2 fixed by it are
    # {0,0}, {3,3}, {0,3} and {1,2}.
    found = sorted(sorted(m) for m in ms.fixed_multisets([0, 2, 1, 3], 2))
    assert found == [[0, 0], [0, 3], [1, 2], [3, 3]]
    assert len(list(combinations_with_replacement(range(4), 2))) == 10


def test_recorded_six_sided_counts():
    record = json.loads(ms.RESULTS.read_text())
    assert record["sides"] == 6
    assert record["direct"]["classes"] == record["burnside"]["classes"]
    direct = record["direct"]
    hist = direct["classes_by_solutions"]
    assert hist == record["burnside"]["classes_by_solutions"]
    assert sum(hist.values()) == direct["classes"] and hist["1"] == 5_416_999
    same = direct["self_mirrors_by_solutions"]
    assert sum(same.values()) == direct["self_mirrors"] == 6850
    for k, count in hist.items():
        assert count >= same.get(k, 0) and (count - same.get(k, 0)) % 2 == 0
    assert 2 * direct["classes_up_to_reflection"] == direct["classes"] + direct["self_mirrors"]
    by_d = record["direct"]["classes_by_distinct_nuts"]
    assert by_d["7"] == 5_623_238  # the classes of sets of distinct nuts (classes.py)
    assert sum(by_d.values()) == record["direct"]["classes"]
    per_ring = record["direct"]["classes_by_rings_around_c0"]
    assert sum(int(k) * v for k, v in per_ring.items()) == 1144 * 6**6
    b = record["burnside"]
    assert b["solvable_distinct"] == 4_048_011_480
    total = b["solvable_distinct"] + b["solvable_repeated"]
    total += sum(k * f for k, f in b["fixed_by_type"].values())
    assert total == 720 * b["classes"]


@pytest.mark.parametrize("count", sorted(ms.EXAMPLES))
def test_comment_examples_are_solvable(count):
    orders = all_orders(6)
    index = {o: j for j, o in enumerate(orders)}
    pool = [orders[index[canonical([int(c) for c in reversed(nut)])]] for nut in ms.EXAMPLES[count]]
    assert count_rings(pool, 6) > 0


def test_three_record_holders_and_their_reflections():
    record = json.loads(ms.RESULTS.read_text())["direct"]
    best = record["maximizers"]
    assert record["maximum"] == 20
    assert len(best) == record["classes_by_solutions"]["20"] == 3
    assert [m["mirror"] for m in best] == [1, 0, 2]
    # Taylor's printed example runs clockwise. Choosing its mirror preserves
    # every solution count but would attribute the wrong puzzle to him.
    example = ms.clockwise_key(ms.EXAMPLES[120])
    assert example == ms.clockwise_key([word[::-1] for word in best[0]["nuts"]])
    assert example != ms.clockwise_key([word[::-1] for word in best[1]["nuts"]])
    for row in best:
        nuts = [tuple(map(int, word)) for word in row["nuts"]]
        assert physical_rings(nuts) == ms.unmarked_solutions(nuts, 6) == 20
        indexed = count_rings(nuts, 6)
        assert indexed == (40 if len(set(nuts)) == 6 else 20)
        images = [sorted(canonical([g[x - 1] for x in nut]) for nut in nuts) for g in renamings(6)]
        symmetries = images.count(sorted(nuts))
        assert row["rings"] * symmetries == 6 * record["maximum"]
        partner = best[row["mirror"]]
        assert sorted(canonical(tuple(map(int, word[::-1]))) for word in partner["nuts"]) in images
        for other in best:
            if other != row:
                assert sorted(tuple(map(int, word)) for word in other["nuts"]) not in images
