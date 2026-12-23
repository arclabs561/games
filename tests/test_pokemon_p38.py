import numpy as np

from pokemon.p38 import compare, orders, paired, pick


def test_matchup_swaps_and_constant_contrast():
    assert orders([1, 2, 3]) == [[1, 2, 3], [2, 1, 3], [3, 2, 1]]
    y = np.array([[[0, 1, 0, 1], [1, 0, 1, 0]]] * 4)
    indices = np.array([[1, 0, 1, 0]] * 4)
    assert pick(y, indices).sum() == 16
    result = compare(y, 1 - indices, indices)
    assert result["interval"] == [1, 1] and result["gained"] == 16
    assert paired(np.tile([1, 0, -1, 0], (4, 1)), 4)["interval"] == [0, 0]
