"""Distribution and preservation invariants for P12 proposals."""

import random
from collections import Counter
from itertools import product

from pokemon.overnight import ITEMS
from pokemon.p12_sampling import FairBox


def box():
    value = FairBox.__new__(FairBox)
    value.names = list("ABCD")
    value.options = {n: ((n, 0, "", ""), (n, 1, "", "")) for n in value.names}
    value.item_tuples = tuple(
        r for r in product(ITEMS, repeat=3) if len([x for x in r if x]) == len({x for x in r if x})
    )
    return value


def test_item_distribution_is_exchangeable():
    b = box()
    marginals = [Counter(row[i] for row in b.item_tuples) for i in range(3)]
    assert marginals[0] == marginals[1] == marginals[2]
    assert len(b.item_tuples) == 136


def test_draw_probability_and_legal_items():
    b = box()
    rng = random.Random(7)
    for _ in range(1000):
        t = b.draw(rng)
        assert b.probability(t) == 1 / (24 * 136 * 8)
        assert len({g[0] for g in t[:3]}) == 3
        held = [g[2] for g in t[:3] if g[2]]
        assert len(held) == len(set(held))


def test_mutation_preserves_other_members():
    b = box()
    rng = random.Random(9)
    t = b.draw(rng)
    for _ in range(1000):
        changed = b.change(t, rng)
        assert sum(a != c for a, c in zip(t, changed, strict=True)) == 1
        assert b.probability(changed) > 0


def test_cross_order_and_duplicate_donors_do_not_bias():
    b = box()
    a = (("A", 0, "", ""), ("B", 0, "", ""), ("C", 0, "", ""), "damage")
    d = (("D", 0, "", ""), *a[1:])
    e = (("D", 0, "", ""), ("B", 1, "", ""), *a[2:])
    profiles = {a: [0, 1], d: [0, 1], e: [1, 0]}
    for mode in ("near", "far", "cover", "random"):
        for seed in range(100):
            x = b.cross(a, [d, e], random.Random(seed), profiles, mode)
            y = b.cross(a, [e, d, d], random.Random(seed), profiles, mode)
            assert x == y
            assert x is not None
            assert b.probability(x[0]) > 0
