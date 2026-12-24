"""The P93 summary recovers planted differences between copying rules."""

import numpy as np
import pytest

from pokemon.p93 import RULES, SEEDS
from pokemon.p93_analysis import report

RANKS = np.arange(1, 11)


def records():
    add = dict(content=5, success=2, prestige=0, conformist=2, baldwin=1, lamarck=3)
    rows = [
        dict(
            rule=k,
            seed=s,
            trios=[[0, 1, 2]] * 599 + [[3, 1, 2]],
            scores=list(np.repeat(np.arange(15.0), 40)),
            # Only prestige names a trio with a member ranked in the lower half.
            named=[[0, 1, 9 if k == "prestige" else 2]] * 4,
            test=[[20 + s + add[k]] * 32] * 4,
        )
        for k in RULES
        for s in range(SEEDS)
    ]
    return dict(revision="x", seconds=1, species=list("ABCDEFGHIJ"), rows=rows)


def test_planted_gaps_and_passengers():
    out = report(records(), RANKS)
    assert out["primary"] == dict(mean=3.0, interval=[3.0, 3.0], p=2 / 1024, seeds_ahead=10)
    assert out["secondary"]["lamarck minus baldwin"]["mean"] == 2
    assert out["secondary"]["conformist minus success"]["p"] == 1
    assert {k: r["passengers"] for k, r in out["rules"].items() if r["passengers"]} == {
        "prestige": 1.0
    }
    assert out["rules"]["content"]["first"] == 0 and out["rules"]["content"]["last"] == 14
    assert out["rules"]["content"]["distinct"] == 2


def test_a_missing_run_is_an_error():
    raw = records()
    raw["rows"].pop()
    with pytest.raises(ValueError, match="Missing"):
        report(raw, RANKS)
