"""P103 gates surviving sources without removing the explicit local-edit path."""

from copy import deepcopy

import pytest

from pokemon import p101_ops, p103_ops
from pokemon.p76_analysis import contributions
from pokemon.p103 import interval
from tests.test_pokemon_p101_ops import configured, starting


def test_copy_exemption_and_dual_gate():
    for sources in ([], [0], [1], [0, 1]):
        assert p103_ops.eligible(dict(copied_first=True, p103_sources=sources))
        assert p103_ops.eligible(dict(copied_first=False, p103_sources=sources)) == (
            sources == [0, 1]
        )


def test_real_population_surviving_contributions_and_fresh_controls():
    sampler = configured()
    row = starting(sampler)
    before = deepcopy(row)
    ids = p103_ops.advance(sampler, row, 1)
    assert len(ids) == 16
    assert row["candidates"][:16] == before["candidates"]
    assert sum(c.get("p101_origin") == "immigrant" for c in row["candidates"][16:]) == 4
    offspring = [c for c in row["candidates"][16:] if c.get("p101_origin") == "offspring"]
    assert offspring
    assert all(
        c["copied_first"] or contributions(c, row["candidates"]) == [0, 1] for c in offspring
    )
    baseline_sampler = configured()
    baseline = starting(baseline_sampler)
    p101_ops.advance(baseline_sampler, baseline, 1)
    assert baseline["candidates"][16:20] == row["candidates"][16:20]


def test_grouped_interval_retains_run_variation():
    data = [[i - 6] * 8 for i in range(12)]
    result = interval(data)
    assert result["mean"] == -0.5
    assert result["interval"][0] < -0.5 < result["interval"][1]
    assert interval([[2] * 8] * 12)["interval"] == [2, 2]
    with pytest.raises(ValueError):
        interval([[2]])
