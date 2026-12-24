import math
from concurrent.futures import ThreadPoolExecutor
from itertools import combinations

import pytest

from pokemon.p80 import (
    BLOCKS,
    BUDGET,
    FIELD,
    check_batch,
    check_field,
    field,
    leaders,
    ordered_batches,
)


def test_exactly_once_independent_of_order():
    raw = field(16)
    check_field(raw, 16)
    assert raw == field(16)
    assert {tuple(sorted(raw[i : i + 3])) for i in range(0, len(raw), 3)} == set(
        combinations(range(16), 3)
    )
    with pytest.raises(ValueError, match="Duplicate"):
        check_field(raw[:-3] + raw[:3][::-1], 16)
    with pytest.raises(ValueError, match="Truncated"):
        check_field(raw[:-1], 16)


def test_balanced_blocks_and_stable_ties():
    counts = [(i + 1) * FIELD // BLOCKS - i * FIELD // BLOCKS for i in range(BLOCKS)]
    assert sum(counts) == math.comb(209, 3) == 1499784
    assert max(counts) - min(counts) == 1
    assert BUDGET == 1819400
    assert leaders([[1, 3], [2, 3], [2, 2]], 2) == [1, 0]
    with ThreadPoolExecutor(2) as pool:
        assert list(ordered_batches(pool, abs, range(-12, 0), 2)) == list(range(12, 0, -1))


def test_first_failure_and_cap():
    row = dict(lengths=[0, 69, 70], games=141, caps=1)
    check_batch([row], 1, 3)
    with pytest.raises(ValueError):
        check_batch([dict(row, games=142)], 1, 3)
