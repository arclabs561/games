"""Independent posterior checks and acquisition information boundaries."""

import json
from pathlib import Path

import numpy as np
import pytest

from pokemon import p113


def test_posterior_matches_one_observation_by_hand():
    means, sd = p113.posterior([0], [1], [0, 1, 63])
    for i, distance in enumerate((0, 1, 6)):
        cross = 0.25 * np.exp(-distance / 2)
        assert means[i] == pytest.approx(0.5 + cross * 0.5 / (0.25 + p113.NOISE))
        assert sd[i] ** 2 == pytest.approx(0.25 - cross**2 / (0.25 + p113.NOISE))


def test_budget_uniqueness_and_common_starts():
    arms = {}
    for arm in p113.ARMS:
        queries = []

        def oracle(g, queries=queries):
            queries.append(g)
            return g.bit_count() / 6

        arms[arm] = p113.search(oracle, 7, 0, arm)
        record = arms[arm]
        assert queries == record["acquired"]
        assert len(queries) == len(set(queries)) == 16
        assert record["selected"] in queries
        assert record["practice"][queries.index(record["selected"])] == max(record["practice"])
        for step, pool in enumerate(record["pools"]):
            assert len(pool) == len(set(pool)) == 16
            assert not set(pool) & set(queries[: 4 + step])
            assert queries[4 + step] in pool
    assert arms["gp"]["acquired"][:4] == arms["uniform"]["acquired"][:4]
    assert arms["gp"]["pools"][0] == arms["uniform"]["pools"][0]


def test_test_luck_cannot_affect_first_split_search():
    first = "".join(
        str((i % 64).bit_count() >= 3).replace("True", "1").replace("False", "0")
        for i in range(128)
    )
    source = {"cases": [dict(i=i, run=1, result=first + "0" * 128) for i in range(2)]}
    before = p113.analyze(source)
    for case in source["cases"]:
        case["result"] = first + "1" * 128
    after = p113.analyze(source)
    for a, b in zip(before["rows"], after["rows"], strict=True):
        for arm in p113.ARMS:
            for key in ("selected", "initial", "acquired", "practice", "pools"):
                assert a["folds"][0][arm][key] == b["folds"][0][arm][key]
            assert a["folds"][0][arm]["heldout"] == 0
            assert b["folds"][0][arm]["heldout"] == 1


def test_cube_order_and_nonwins():
    raw = list("0" * 256)
    raw[64 + 3] = "1"
    raw[128] = "C"
    raw[192] = "D"
    values = p113.cube({"result": "".join(raw)})
    assert values[1, 3] == 1
    assert values.sum() == 1
    with pytest.raises(ValueError):
        p113.cube({"result": "0" * 255})


def test_case_averaging_and_reproduction(monkeypatch):
    path = Path(p113.HERE / "results/p113.json")
    recorded = json.loads(path.read_text())
    # At 312 of the 2,304 steps the best candidates tie, and the last bit of the linear
    # algebra, which differs between machines, picks one. Follow the recorded pick, but
    # only where it ties for best here.
    choices = {}
    for row in recorded["rows"]:
        for fold in row["folds"]:
            gp = fold["gp"]
            for k, pool in enumerate(gp["pools"], start=4):
                key = tuple(gp["acquired"][:k]), tuple(gp["practice"][:k]), tuple(pool)
                assert choices.setdefault(key, gp["acquired"][k]) == gp["acquired"][k]
    posterior = p113.posterior

    def follow(observed, values, candidates):
        means, sd = posterior(observed, values, candidates)
        i = candidates.index(choices[tuple(observed), tuple(values), tuple(candidates)])
        assert means[i] + sd[i] >= (means + sd).max() - 1e-12
        means[i] += 1
        return means, sd

    monkeypatch.setattr(p113, "posterior", follow)
    rebuilt = p113.build()
    assert rebuilt == recorded
    assert len(recorded["rows"]) == recorded["primary"]["n"] == 96
    differences = []
    for row in recorded["rows"]:
        expected = sum(f["gp"]["heldout"] - f["uniform"]["heldout"] for f in row["folds"]) / 2
        assert expected == row["difference"]
        differences.append(expected)
    assert recorded["primary"]["mean"] == np.mean(differences)
    assert p113.article(recorded) == path.with_suffix(".md").read_text()
