import numpy as np
import pytest

from pokemon.tower_power import components, design, power


def test_recover_orthogonal_effects():
    # Row offsets ±3, list offsets ±2 and alternating interaction ±1.
    assert components([[6, 0], [-2, -4]]) == pytest.approx([16, 6, 4])
    assert components([[1, -1], [-1, 1]]) == pytest.approx([-2, -2, 4])
    with pytest.raises(ValueError):
        components([[0, np.nan], [1, 2]])


def test_shared_list_noise_does_not_shrink_with_more_runs():
    assert power(0.4, 0) == pytest.approx(0.05)
    assert power(1, 2.802) == pytest.approx(0.8, abs=0.001)
    assert design([0, 24, 0], 28, 24)["se"] == design([0, 24, 0], 56, 24)["se"] == 1
    assert design([1, 1, 1], 28, 24)["requests"] == 13440
