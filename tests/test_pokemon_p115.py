"""Rule grammar, genuine ancestry and same-state action comparisons."""

import random
from copy import deepcopy

import pytest

from pokemon import p115_ops as gp
from pokemon.p115 import behavior, summarize


def test_generation_preserves_inputs_and_reports_real_dual_rules():
    rng = random.Random(115)
    programs = [[]]
    while len(programs) < 8:
        p = gp.fresh(rng)
        if p not in programs:
            programs.append(p)
    before = deepcopy(programs)
    children, births = gp.advance(programs, list(range(8)), rng)
    assert programs == before and children[0] == [] and len(children) == 8
    assert len({gp.key(p) for p in children}) == 8
    assert any(b["origin"] == "mating" for b in births)
    for child, birth in zip(children[2:], births, strict=True):
        gp.validate(child)
        if birth["origin"] == "mating":
            a, b = [programs[i] for i in birth["parents"]]
            assert gp.dual(child, a, b)
    with pytest.raises(ValueError):
        gp.validate([["always", "arbitrary code"]])


def test_shared_prefix_does_not_count_later_actions_as_same_state():
    a = dict(commands=[["move 1", "move 1"], ["move 2", "move 1"]])
    b = dict(commands=[["move 1", "move 2"], ["move 1", "move 1"]])
    result = behavior(a, b)
    assert result["sequence_difference"] and not result["first_shared_p1_difference"]
    assert result["shared_joint_prefix"] == 0


def test_bootstrap_keeps_runs_together():
    rows = [dict(fixed=[0] * 70, evolved=[1] * i + [0] * (70 - i)) for i in range(12)]
    result = summarize(rows)
    assert result["mean"] == pytest.approx(5.5 / 70)
    assert result["interval"][0] < result["mean"] < result["interval"][1]
