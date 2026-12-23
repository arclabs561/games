from fractions import Fraction

import numpy as np

from pokemon.frontier_examples import read
from pokemon.frontier_synthesis import report
from pokemon.p50 import summarize


def test_measured_field_threshold():
    derived = report()
    assert derived == read("frontier-synthesis")
    mix = derived["vulnerability"]
    assert Fraction(mix["threshold"]) == Fraction(4, 79)
    matrix = read("p48")["generations"][2]["matrix"]
    t = Fraction(mix["threshold"])
    scores = [
        (1 - t) * sum(Fraction(v) for v in row) / 15 + t * Fraction(row[12]) for row in matrix
    ]
    assert scores[2] == max(scores) == scores[mix["first"]]
    assert (1 - t) / 15 + t == Fraction(mix["share"])
    assert min(sum(Fraction(matrix[k][j]) for k in (2, 11, 12)) / 3 for j in range(15)) == Fraction(
        17, 48
    )


def test_p50_reproduces_all_checkpoints():
    data = read("p50")
    assert summarize(data["rows"]) == data["summary"]
    assert sum(sum(r["training"].values()) for r in data["rows"]) + 32 * 20 * 10 == data["games"]
    assert len({tuple(r["path"][-1]["team"]) for r in data["rows"]}) == 32
    assert sum(data["summary"]["changes"]) == 580
    assert np.isclose(np.mean(data["summary"]["late"]), 0.49125)


def test_p49_average_and_exposure():
    a = read("frontier-synthesis")["aggregate"]
    assert np.allclose(np.array(a["scores"])[:, 0], [0.7984375, 0.569921875, 0.559375])
    for item in a["contrasts"].values():
        assert item["better"] + item["equal"] + item["worse"] == 256
    assert read("frontier-synthesis")["sensitivity"]["move"]["n"] == 349
