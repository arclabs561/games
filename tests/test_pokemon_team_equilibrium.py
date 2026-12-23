from fractions import Fraction

import pytest

from pokemon.frontier_examples import read
from pokemon.team_equilibrium import certificate


def test_transitive_and_cyclic_controls():
    cycle = certificate([[0.5, 1, 0], [0, 0.5, 1], [1, 0, 0.5]])
    assert cycle["weights"] == ["1/3"] * 3 and cycle["residual_fraction"] == 1
    line = certificate([[0.5, 0.75, 1], [0.25, 0.5, 0.75], [0, 0.25, 0.5]])
    assert line["weights"] == ["1", "0", "0"] and line["residual_fraction"] == 0
    with pytest.raises(ValueError):
        certificate([[0.5, 0.7], [0.5, 0.5]])


def test_certified_against_every_opponent():
    for r, g in zip(read("team-equilibrium"), read("p48")["generations"], strict=True):
        x = [Fraction(v) for v in r["weights"]]
        assert len(x) == 15 and min(x) >= 0 and sum(x) == 1
        for col in zip(*g["matrix"], strict=True):
            assert sum(a * b for a, b in zip(x, map(Fraction, col), strict=True)) >= Fraction(1, 2)
        assert certificate(g["matrix"])["residual_fraction"] == r["residual_fraction"]
