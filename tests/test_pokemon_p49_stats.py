import copy

import numpy as np
import pytest

from pokemon.p49_stats import summarize


def fixture():
    rows = [
        dict(
            generation=g,
            seed=s,
            results=np.full((3, 4, 5, 2), "L").tolist(),
            team=[],
            opponent=[],
            static=[],
            founder=[],
        )
        for g in range(1, 5)
        for s in range(64)
    ]
    return rows, [[[] for _ in range(5)] for _ in range(4)]


def test_champion_perspective_and_pairing():
    rows, champions = fixture()
    for r in rows:
        r["results"][1][0] = np.full((5, 2), "W").tolist()
        r["results"][2][1] = np.full((5, 2), "W").tolist()
        r["results"][0][2] = np.full((5, 2), "D").tolist()
        r["results"][0][3] = np.full((5, 2), "C").tolist()
    report = summarize(rows, champions)
    for r in report:
        assert r["effect"]["gain"] == r["pilot"]["gain"] == 1
        assert r["effect"]["interval"] == [1, 1]
        assert r["effect"]["better"] == 64 and r["effect"]["advance"]
        assert r["scores"][1][0] == 1 and r["scores"][2][0] == 0
        assert r["scores"][0][2:] == [0.5, 0.5]
        assert r["draws"] == r["caps"] == 640
        assert r["champions"][0]["scores"] == r["scores"]


def test_invalid_panel_and_outcomes():
    rows, champions = fixture()
    for broken in [rows[:-1], rows[::-1]]:
        with pytest.raises(ValueError):
            summarize(broken, champions)
    rows[0]["results"][0][0][0][0] = "unknown"
    with pytest.raises(ValueError):
        summarize(rows, champions)


def test_whole_seed_effects_and_no_difference():
    rows, champions = fixture()
    baseline = summarize(rows, champions)
    assert all(r["effect"]["p"] == r["effect"]["holm"] == 1 for r in baseline)
    changed = copy.deepcopy(rows)
    changed[0]["results"][1][0] = np.full((5, 2), "W").tolist()
    result = summarize(changed, champions)[0]
    assert result["effect"]["better"] == 1 and result["effect"]["equal"] == 63
    assert result["effect"]["gain"] == 1 / 64
    assert result["effect"]["iqm"] == 0
    assert not result["effect"]["advance"]
