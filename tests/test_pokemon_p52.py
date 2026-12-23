import itertools

import pytest

from pokemon.p52 import EDGES, ORDERS, POLICIES, summarize


def test_complete_factorial_and_reversal():
    rows = [
        dict(edge=e, policy=p, orders=o, outcomes=[["W", "W"] for _ in range(32)])
        for e, p, o in itertools.product(EDGES, POLICIES, ORDERS)
    ]
    assert len(rows) * 64 == 8448
    rows[1]["outcomes"] = [["L", "L"] for _ in range(32)]
    result = summarize(rows)
    assert result[0]["policies"][0]["baseline"] == 1
    assert result[0]["policies"][0]["minimum"] == 0
    assert result[0]["policies"][0]["reversals"] == [ORDERS[1]]
    with pytest.raises(ValueError):
        summarize(rows[:-1])
