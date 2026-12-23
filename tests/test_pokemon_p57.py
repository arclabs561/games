import json
from pathlib import Path

import pytest

from pokemon.p55_analysis import summarize as summarize55
from pokemon.p57 import rank, summarize, train


def test_ranking_protects_bottom_three_then_mean_then_roster():
    teams = [[5], [4], [3], [2]]
    matrix = [[0] * 3 + [8] * 9, [4] * 12, [4] * 3 + [5] * 9, [4] * 3 + [5] * 9]
    assert rank(teams, matrix, False) == [0, 3, 2, 1]
    assert rank(teams, matrix, True) == [3, 2, 1, 0]


def test_selection_changes_following_generation(monkeypatch):
    pool = [dict(species=str(i)) for i in range(18)]
    founders = [list(range(i * 3, i * 3 + 3)) for i in range(6)]
    inherited = []
    monkeypatch.setattr("pokemon.p57.generate", lambda *args: pool)
    monkeypatch.setattr("pokemon.p57.initial", lambda *args: founders)
    monkeypatch.setattr("pokemon.p57.panel", lambda *args, **kw: ["opponent"] * 12)

    def proposals(history, *args):
        inherited.append(history[-1]["order"][0])
        return history[-1]["teams"], [], []

    def games(*args, **kw):
        assert kw["policy"] == "VV"
        return [["LLLL"] * 3 + ["WWWW"] * 9, ["WWLL"] * 12] + [["LLLL"] * 12 for _ in range(4)]

    monkeypatch.setattr("pokemon.p57.proposals", proposals)
    monkeypatch.setattr("pokemon.p57.games", games)
    result = train(None, dict(i=0))
    assert inherited == [0, 1] * 7
    assert result["teams"] == [[pool[i] for i in founders[j]] for j in (0, 1)]


def rows():
    return [
        dict(
            i=i,
            teams=["mean", "tail"],
            practice={"W": 4608},
            test=[["LLLLLLLL"] * 32, ["WWWWWWWW"] * 32],
        )
        for i in range(64)
    ]


def test_summary_recounts_full_budget_and_paired_effect():
    result = summarize(rows())
    assert result["changed"] == 64
    assert sum(result["counts"].values()) == 327680
    assert result["difference"]["mean"] == 1
    assert result["difference"]["interval"] == [1, 1]
    assert result["advance"]


@pytest.mark.parametrize("fault", ["budget", "code", "shape", "duplicate", "paired"])
def test_rejects_invalid_run(fault):
    data = rows()
    if fault == "budget":
        data[0]["practice"]["W"] -= 1
    elif fault == "code":
        data[0]["practice"] = {"X": 4608}
    elif fault == "shape":
        data[0]["test"][0].pop()
    elif fault == "duplicate":
        data[-1]["i"] = 0
    else:
        data[0]["teams"] = ["same", "same"]
    with pytest.raises(ValueError):
        summarize(data)


def test_p55_recounts_unchanged_after_shared_analysis_refactor():
    data = json.loads(Path("pokemon/results/p55.json").read_text())
    assert summarize55(data["rows"]) == data["summary"]
