import json
from pathlib import Path

import pytest

from pokemon.p56 import POLICIES, evaluate, summarize


def rows(patterns=("LLLL", "WWWW", "WWLL", "WWWW")):
    return [
        dict(
            i=i,
            outcomes={
                key: [[pattern] * 32 for _ in range(4)]
                for key, pattern in zip(POLICIES, patterns, strict=True)
            },
        )
        for i in range(64)
    ]


def test_crossed_effect_changes_focal_player_at_each_fixed_opponent():
    result = summarize(rows())
    assert result["means"] == dict(GG=0, VG=1, GV=0.5, VV=1)
    assert result["by_opponent"] == [1, 0.5]
    assert result["difference"] == result["iqm"] == 0.75
    assert result["interval"] == [0.75, 0.75]
    assert result["better"] == 64
    assert result["worse"] == result["tied"] == 0
    assert result["advance"]
    assert sum(result["counts"].values()) == 64 * 4 * 4 * 32 * 4


def test_ties_include_draw_and_cap_half_points():
    result = summarize(rows(("WWLL", "DDDD", "CCCC", "WLWL")))
    assert result["difference"] == 0
    assert result["interval"] == [0, 0]
    assert result["p"] == 1
    assert result["tied"] == 64
    assert not result["advance"]


def test_average_gain_cannot_hide_loss_against_one_player():
    result = summarize(rows(("LLLL", "WWWW", "WWWW", "WWLL")))
    assert result["difference"] == 0.25
    assert result["by_opponent"] == [1, -0.5]
    assert not result["advance"]


@pytest.mark.parametrize("fault", ["duplicate", "missing_run", "missing_policy", "unknown_policy"])
def test_rejects_incomplete_crossed_design(fault):
    data = rows()
    if fault == "duplicate":
        data[-1]["i"] = 0
    elif fault == "missing_run":
        data.pop()
    elif fault == "missing_policy":
        del data[0]["outcomes"]["VG"]
    else:
        data[0]["outcomes"]["XX"] = data[0]["outcomes"].pop("VG")
    with pytest.raises(ValueError):
        summarize(data)


def test_evaluation_uses_identical_teams_opponents_and_seeds_for_all_players(monkeypatch):
    seen = []
    teams, opponents = object(), object()
    monkeypatch.setattr("pokemon.p56.panel", lambda *a, **kw: opponents)

    def games(proc, team, rival, pairs, label, policy):
        seen.append((team, rival, pairs, label, policy))
        return policy

    monkeypatch.setattr("pokemon.p56.games", games)
    result = evaluate(None, dict(i=7, teams=teams))
    assert result["outcomes"] == {key: key for key in POLICIES}
    assert seen == [(teams, opponents, 2, "P56-test-7", key) for key in POLICIES]


def test_saved_result_recounts():
    path = Path("pokemon/results/p56.json")
    if not path.exists():
        pytest.skip("P56 run has not been published")
    data = json.loads(path.read_text())
    assert summarize(data["rows"]) == data["summary"]
