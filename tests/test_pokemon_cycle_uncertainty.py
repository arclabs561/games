from itertools import combinations

import pytest

from pokemon.cycle_uncertainty import sign_test, summary


def fixtures():
    draw = dict(winner="", cap=0)
    return [
        dict(
            generation=g,
            pairs=[
                dict(a=a, b=b, first=[draw] * 16, second=[draw] * 16)
                for a, b in combinations(range(15), 2)
            ],
        )
        for g in range(1, 5)
    ]


def test_conditional_sign_probabilities():
    assert sign_test(0, 0) == 1
    assert sign_test(8, 8) == 1
    assert sign_test(16, 0) == 2 / 65536
    assert sign_test(4, 0) == 0.125
    with pytest.raises(ValueError):
        sign_test(-1, 2)


def test_clear_cycle_survives_family_correction():
    data = fixtures()
    for p in data[0]["pairs"]:
        if (p["a"], p["b"]) in [(0, 1), (1, 2), (0, 2)]:
            p["first"] = [dict(winner="p2" if p["b"] == 2 and p["a"] == 0 else "p1", cap=0)] * 16
            p["second"] = [dict(winner="p1" if p["b"] == 2 and p["a"] == 0 else "p2", cap=0)] * 16
    result = summary(data)
    assert result["generations"][0]["corrected_cycles"] == [[0, 1, 2]]
    p = data[0]["pairs"][0]
    p["first"] = [dict(winner="", cap=1)] * 16
    result = summary(data)
    assert not result["generations"][0]["corrected_cycles"]
    assert result["edges"][0]["excluded_caps"] == 16
    data[0]["pairs"].pop()
    with pytest.raises(ValueError, match="Incomplete"):
        summary(data)
