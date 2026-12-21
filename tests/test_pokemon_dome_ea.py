import itertools
import json
from pathlib import Path

from pokemon.dome_ea import join, recorded, search


def test_join_matches_full_roster_enumeration():
    names = tuple("ABCDEF")
    trios = list(itertools.permutations(names, 3))
    islands = [{t: (int(t[0] == "A"),) for t in trios}, {t: (int(t[2] == "F"),) for t in trios}]
    expected = [p for p in itertools.permutations(names) if p[0] == "A" and p[-1] == "F"]
    answer = join(islands)
    assert answer["wins"] == 2
    assert answer["feasible"] == 720
    assert {a + b for a, b in answer["ties"]} == set(expected)


def test_both_methods_spend_identical_budgets():
    for method in ("islands", "random"):
        seen = set()

        def score(slot, trio, seen=seen):
            assert (slot, trio) not in seen
            seen.add((slot, trio))
            return (int("A" in trio), int(trio[0] == "B"))

        result = search("ABCDEFGH", score, budget=40, method=method)
        assert len(seen) == result["evaluations"] == 40
        assert result["battles"] == 80
        assert len(result["history"]) == 20
        assert all(set(a).isdisjoint(b) for a, b in result["best"]["ties"])


def test_recorded_uses_no_test_outcomes():
    root = Path(__file__).resolve().parents[1]
    data = json.loads((root / "pokemon/results/dome.json").read_text())
    answer = recorded(data)
    data["test"] = None
    data["held"] = None
    assert recorded(data) == answer
    assert answer["new_battles"] == 0
    assert answer["wins"] >= max(r["wins"] for r in data["candidates"])
