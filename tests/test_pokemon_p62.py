import pytest

from pokemon.p62 import interval, summarize


def game(win):
    return dict(winner="p1" if win else "p2", capped=False, commands=["move 1"])


def test_first_loss_and_censoring():
    paths = [[game(True)] * 70, [game(True)] * 35 + [game(False)], [game(False)]]
    r = summarize([dict(species=n) for n in ("A", "B", "C")], paths)
    assert r["lengths"] == [70, 35, 0]
    assert r["faced35"] == 2 and r["faced70"] == 1
    assert r["clear35"] == 2 and r["clear70"] == 1 and r["games"] == 107
    with pytest.raises(ValueError):
        summarize([dict(species="A")], [[game(False), game(True)]])


def test_wilson_zero_and_full():
    low, high = interval(0, 200)
    assert abs(low) < 1e-10 and 0.018 < high < 0.020
    assert interval(200, 200)[0] == pytest.approx(1 - high)


def test_loss_to_silver_is_an_encounter():
    r = summarize([dict(species="A")], [[game(True)] * 34 + [game(False)]])
    assert r["faced35"] == 1 and r["clear35"] == 0
    assert r["faced70"] == 0 and r["clear70"] == 0
