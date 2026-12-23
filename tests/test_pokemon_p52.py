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


def test_recorded_cycle_sensitivity():
    import json
    from pathlib import Path

    data = json.loads(Path("pokemon/results/p52.json").read_bytes())
    assert json.loads(json.dumps(summarize(data["rows"]))) == data["summary"]
    assert data["games"] == 8448 and data["caps"] == 0
    assert [e["policies"][0]["baseline"] for e in data["summary"]] == [1, 1, 62 / 64]
    assert data["summary"][2]["policies"][0]["minimum"] == 2 / 64
