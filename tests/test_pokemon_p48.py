import itertools
import json
from pathlib import Path

from pokemon.p48 import point, summarize


def test_ties_caps_and_known_cycle():
    assert point(dict(cap=0, winner="")) == 0.5
    assert point(dict(cap=1, winner="p1")) == 0.5
    teams = [dict(team=i) for i in range(15)]
    field = [dict(outcomes=[[dict(win=0)], [], [dict(win=1)]]) for _ in range(5)]
    pairs = []
    for a, b in itertools.combinations(range(15), 2):
        w = "p1" if (a, b) in [(0, 1), (1, 2)] else "p2" if (a, b) == (0, 2) else ""
        reverse = {"p1": "p2", "p2": "p1", "": ""}[w]
        pairs.append(
            dict(
                a=a,
                b=b,
                first=[dict(winner=w, cap=0)] * 16,
                second=[dict(winner=reverse, cap=0)] * 16,
            )
        )
    result = summarize(teams, pairs, field)
    assert result["cycles"] == result["replicated_cycles"] == [[0, 1, 2]]
    assert result["matrix"][0][2] == 0
    assert result["ties"] == 102 * 32


def test_recorded_crossplay():
    path = Path("pokemon/results/p48.json")
    if not path.exists():
        return
    data = json.loads(path.read_text())
    prior = json.loads(Path("pokemon/results/p46.json").read_text())["rows"]
    assert data["games"] == 4 * 105 * 32
    for g in data["generations"]:
        fields = sorted(
            (r for r in prior if r["generation"] == g["generation"]), key=lambda r: r["seed"]
        )
        result = summarize(g["teams"], g["pairs"], fields)
        assert all(g[k] == v for k, v in result.items())
        assert {(p["a"], p["b"]) for p in g["pairs"]} == set(itertools.combinations(range(15), 2))
