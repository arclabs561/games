import numpy as np
import pytest

from pokemon.tower_growth import summarize


def test_quartiles_pairing_and_collapse():
    b = np.tile([0, 1, 2], (2, 1000, 2, 97, 1))
    b[0, :10, 0, 64] = [0, 1, 3]
    b[1, :, 0, 64] = [2, 1, 0]  # Same unordered trio.
    b[1, 999, 1, 64] = [0, 1, 3]
    w = np.zeros((2, 1000, 2), dtype=np.int64)
    w[0, :, :] = [200, 220]
    w[1, :, :] = [230, 200]
    r = summarize(b, w)
    assert r["arms"]["evolution"]["persistent_collapse"] == [11, 1]
    assert r["arms"]["control"]["persistent_collapse"] == [1, None]
    assert r["arms"]["evolution"]["retained"]["median"][:11] == [1.5] * 10 + [1]
    assert r["paired_difference"]["median"] == [5] * 1000
    assert r["paired_difference"]["q25"] == [-7.5] * 1000
    assert r["arms"]["control"]["wins"]["median"] == [210] * 1000


def test_reject_invalid_shapes_and_trios():
    b = np.tile([0, 1, 2], (1, 1000, 2, 97, 1))
    with pytest.raises(ValueError, match="complete"):
        summarize(b[:, :999], np.zeros((1, 999, 2)))
    b[0, 0, 0, 0] = [1, 1, 2]
    with pytest.raises(ValueError, match="Repeated"):
        summarize(b, np.zeros((1, 1000, 2)))
