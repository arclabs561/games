import pytest

from pokemon.frontier_examples import read
from pokemon.p44 import summarize


def test_every_opening_and_paired_control():
    data = read("p44")
    assert data["summary"] == summarize(data["panels"])
    assert data["games"] == 320 * (4 * 7 + 1) and data["caps"] == 0
    for group in data["summary"].values():
        assert group["matches"] == 320
        assert group["helped"] + group["hurt"] + group["unchanged"] == 320
        assert group["persisted"] + group["reversed"] + group["vanished"] == group["initial_gain"]
    data["panels"][0]["rows"][0]["repeats"][0][2] ^= 1
    with pytest.raises(ValueError, match="Broken control"):
        summarize(data["panels"])
