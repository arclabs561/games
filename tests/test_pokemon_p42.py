import random

import pytest

from pokemon.p42 import ACTION, WHEN, mutate, summarize


def test_mutation_stays_inside_grammar():
    rng = random.Random(2)
    program = []
    for _ in range(1000):
        program = mutate(program, rng)
        assert len(program) <= 3
        assert all(c in WHEN and a in ACTION for c, a in program)


def test_paired_summary():
    rows = [dict(evolved=dict(wins=40), baseline=dict(wins=32)) for _ in range(5)]
    assert summarize(rows) == dict(difference=0.125, interval=[0.125, 0.125])
    rows[0]["evolved"]["wins"] = 0
    assert summarize(rows)["difference"] == pytest.approx(0)


def test_recorded_support_outcomes():
    import json
    from pathlib import Path

    data = json.loads(Path("pokemon/results/p42.json").read_text())
    assert summarize(data["rows"]) == {k: data[k] for k in ("difference", "interval")}
    assert sum(row["baseline"]["wins"] for row in data["rows"]) == 92
    assert sum(row["evolved"]["wins"] for row in data["rows"]) == 83
    assert sum(row["evolved"]["support"]["Reflect"] for row in data["rows"]) == 129
