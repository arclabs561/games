import json
from pathlib import Path

import pytest

from pokemon.p68 import analyze, metrics, partition, score
from tests.numeric import same


def test_entire_bank_and_overlapping_species_trios_excluded():
    rows: list[dict] = [
        dict(bank=b, team=[dict(species=str(x)) for x in (f"bank{b}", f"row{i}", "common")])
        for b in range(8)
        for i in range(30)
    ]
    rows[30]["team"] = rows[0]["team"][::-1]
    train, test = partition(rows, 0)
    assert test == list(range(30)) and 30 not in train and len(train) == 209
    assert not set(train) & set(test)


def test_constant_spread_and_outcome_validation():
    value = metrics([0.5, 0.5, 0.5], [0, 0.5, 1])
    assert value["mae"] == pytest.approx(1 / 3) and value["spread_ratio"] == 0
    assert score("WLDC" * 16) == 0.5
    with pytest.raises(ValueError):
        score("W" * 63)


def test_recorded_predictions_and_thirds():
    source = Path("pokemon/results/p66.json")
    target = Path("pokemon/results/p68.json")
    if not target.exists():
        pytest.skip("Pending P66 results")
    result = json.loads(target.read_bytes())
    data = json.loads(source.read_bytes())
    assert len(result["rows"]) == 240
    for model in result["models"].values():
        assert len(model["folds"]) == 8 and sum(t["n"] for t in model["thirds"]) == 240
        assert sum(t["n"] * t["observed"] for t in model["thirds"]) / 240 == pytest.approx(
            sum(r["test"] for r in result["rows"]) / 240
        )
    rebuilt = analyze(data)
    assert same(rebuilt["rows"], result["rows"]) and same(rebuilt["models"], result["models"])
    for row in data["rows"]:
        row["scores"]["guided"]["test"] = "W" * 64
    changed = analyze(data)
    assert [r["predictions"] for r in changed["rows"]] == [
        r["predictions"] for r in rebuilt["rows"]
    ]
