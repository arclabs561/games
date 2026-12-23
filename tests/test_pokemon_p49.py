import json
from pathlib import Path

from pokemon.p49 import POLICIES, evaluate
from pokemon.p49_stats import summarize


def test_frozen_panel_and_recount():
    results = Path("pokemon/results")
    report = json.loads((results / "p49.json").read_bytes())
    reference = json.loads((results / "p46.json").read_bytes())
    champions, rows = [], []
    for g in report["generations"]:
        panel = [c["team"] for c in g["champions"]]
        assert panel == [
            r["teams"]["evolved"] for r in reference["rows"] if r["generation"] == g["generation"]
        ]
        champions.append(panel)
        for row in g["examples"]:
            rows.append(dict(row, generation=g["generation"]))
            if row["static"] == row["team"]:
                assert row["results"][1] == row["results"][2]
    rebuilt = summarize(rows, champions)
    for g in report["generations"]:
        for row in g["examples"]:
            row.pop("results")
    assert rebuilt == report["generations"]
    assert sum(report["training"].values()) == 256 * 5 * 6 * 6 * 2 * 2
    assert report["tests"] == 256 * 5 * 3 * 4 * 2
    assert sum(report["training"].values()) + report["tests"] == report["games"]


def test_crossplay_keeps_each_matchup_seed_and_pairs_both_roles(monkeypatch):
    def check(proc, request):
        jobs = request["games"]
        assert len(jobs) == 60
        assert len({r["seed"] for r in jobs}) == 5
        for k in range(5):
            assert len({r["seed"] for r in jobs[k::5]}) == 1
            assert all(r["team"] == k for r in jobs[k::5])
        assert [r["policy"] for r in jobs[::5]] == list(POLICIES) * 3
        return [["W", "L"]] * 60

    monkeypatch.setattr("pokemon.p49.ask", check)
    row = evaluate(
        None, {"record": dict(generation=1, seed=4, team=1, founder=2, static=3)}, [list(range(5))]
    )
    assert row["results"][2][3][4] == ["W", "L"]
