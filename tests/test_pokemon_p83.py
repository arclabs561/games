from itertools import product

import numpy as np
import pytest

from pokemon.p83 import ORDERS, SWAPS, aggregate, combine, edges, trend


def test_each_swap_is_a_perfect_matching():
    assert edges(1, 2) == [(0, 1), (2, 3), (4, 5)]
    for a, b in SWAPS:
        pairs = edges(a, b)
        assert sorted(i for row in pairs for i in row) == list(range(6))
        for i, j in pairs:
            assert {k for k in range(3) if ORDERS[i][k] != ORDERS[j][k]} == {a, b}


def test_all_binary_score_patterns_and_threshold_identity():
    for data in product([0, 7], repeat=6):
        r = aggregate([data])
        for j, (a, b) in enumerate(SWAPS):
            count = 0
            for i, p in enumerate(ORDERS):
                q = list(p)
                q[a], q[b] = q[b], q[a]
                count += data[i] != data[ORDERS.index(tuple(q))]
            assert r["swaps"][j] == [count // 2, 7 * count // 2, count // 2, int(count != 0)]
        assert sum(r["ss6"]) == pytest.approx(36 * np.var(data))
        assert r["ss6"][1] == pytest.approx(36 * np.var(np.reshape(data, (3, 2)), axis=1).mean())


def test_unequal_block_sizes_and_zero_spread():
    x = aggregate([[0, 0, 7, 7, 70, 70]])
    y = aggregate([[6] * 6] * 3)
    r = combine([x, y])
    assert r["gap"] == 25
    assert r["span"][70] == 1 and r["span"][0] == 3
    assert r["lead"][0][6] == 4 and r["lead"][0][69] == 4
    assert r["ss6"][1] == 0
    assert trend([x, y], 0)["blocks"] == [[1, 6, 0], [3, 0, 0]]
    assert combine([y])["interval"] == [0, 0]


@pytest.mark.parametrize("bad", [[[0] * 5], [[71] * 6], [[-1] * 6], [[1.5] * 6]])
def test_invalid(bad):
    with pytest.raises(ValueError):
        aggregate(bad)
