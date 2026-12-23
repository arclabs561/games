import numpy as np
import pytest

from pokemon.p22 import summarize


def test_shared_starts_and_boss_boundaries():
    d = np.full((6, 15, 16), 34)
    d[1:] += 1
    report = summarize(d)
    assert report["learned"]["silver"] == 1200
    assert report["base"]["silver"] == 0 and report["base"]["starts"] == 240
    assert report["change"]["interval"] == [1, 1]
    d[0, 0, 0] = -1
    with pytest.raises(ValueError):
        summarize(d)
