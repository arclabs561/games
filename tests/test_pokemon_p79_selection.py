"""Exhaustive small contests and an exact-arithmetic survivor oracle."""

from fractions import Fraction
from itertools import permutations, product

import pytest

from pokemon.p79_selection import choose, trace


def oracle(draw, scores, order):
    def middle(values):
        s = sorted(Fraction(v) for v in values)
        return (s[(len(s) - 1) // 2] + s[len(s) // 2]) / 2

    remaining = set(draw)
    result = []
    for case in order:
        values = [scores[str(i)][case] for i in remaining]
        center = middle(values)
        epsilon = middle([abs(v - center) for v in values])
        remaining = {i for i in remaining if max(values) - scores[str(i)][case] <= epsilon}
        result.append((case, max(values), epsilon, remaining.copy()))
        if len(remaining) == 1:
            break
    return result


def test_exhaustive_binary_contests_all_case_orders():
    draw = [8, 2, 5]
    orders = list(permutations(range(4)))
    for bits in product(range(2), repeat=12):
        scores = {str(i): list(bits[j * 4 : j * 4 + 4]) for j, i in enumerate(draw)}
        for order in orders:
            expected = oracle(draw, scores, order)
            actual = trace(draw, scores, order)
            assert [
                (s["case"], s["best"], s["mad"], set(s["survivors"])) for s in actual
            ] == expected
            assert choose(draw, scores, order) == min(expected[-1][-1])


def test_equality_is_inclusive_and_mad_recomputed_after_elimination():
    scores = {"0": [0, 0, 0, 0], "1": [2, 4, 0, 0], "2": [4, 6, 0, 0]}
    steps = trace([0, 1, 2], scores, [0, 1, 2, 3])
    assert steps == [
        dict(case=0, best=4, mad=2, survivors=[1, 2]),
        dict(case=1, best=6, mad=1, survivors=[2]),
    ]


def test_ties_use_smallest_id_and_inputs_are_unchanged():
    draw, order = [9, 4, 7], [3, 2, 1, 0]
    scores = {str(i): [5] * 4 for i in draw}
    assert choose(draw, scores, order) == 4
    assert len(trace(draw, scores, order)) == 4
    assert draw == [9, 4, 7] and order == [3, 2, 1, 0]
    assert scores == {str(i): [5] * 4 for i in draw}


@pytest.mark.parametrize(
    "draw,scores,order",
    [
        ([0, 0, 1], {"0": [1] * 4, "1": [2] * 4}, [0, 1, 2, 3]),
        ([0, 1, 2], {}, [0, 1, 2, 3]),
        ([0, 1, 2], {str(i): [1] * 4 for i in range(3)}, [0, 1, 1, 3]),
        ([False, 1, 2], {str(i): [1] * 4 for i in range(3)}, [0, 1, 2, 3]),
        ([0, 1, 2], {str(i): [1.0] * 4 for i in range(3)}, [0, 1, 2, 3]),
    ],
)
def test_rejects_malformed_contests(draw, scores, order):
    with pytest.raises(ValueError):
        trace(draw, scores, order)
