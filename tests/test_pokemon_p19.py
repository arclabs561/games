import pytest

from pokemon.p19 import mixed


def test_matching_pennies_requires_mixing():
    r = mixed([[1, -1], [-1, 1]])
    assert r["probabilities"] == pytest.approx([0.5, 0.5])
    assert r["value"] == pytest.approx(0)


def test_dominated_row_and_rectangular_game():
    r = mixed([[1, 2, 3], [0, 0, 0]])
    assert r["probabilities"] == pytest.approx([1, 0])
    assert r["value"] == pytest.approx(1)
    with pytest.raises(ValueError):
        mixed([[float("nan")]])
