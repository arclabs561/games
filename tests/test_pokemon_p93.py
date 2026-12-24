"""The P93 summary recovers planted differences between copying rules."""

import json

import numpy as np
import pytest

from pokemon.p93 import RULES, SEEDS
from pokemon.p93_analysis import member_ranks, report
from pokemon.tower_pvalues import HERE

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


def test_committed_summary_and_note_match_the_records():
    raw, source = (json.loads((HERE / f).read_bytes()) for f in ("p93.json", "p75.json"))
    out = report(raw, member_ranks(source))
    assert (HERE / "p93-summary.json").read_text() == json.dumps(out, indent=2) + "\n"
    note = (HERE / "p93.md").read_text().replace("−", "-")
    for r in out["rules"].values():
        low, high = min(r["seeds"]), max(r["seeds"])
        assert f"| {r['mean']:.2f} | {low:.2f} to {high:.2f} | {r['passengers']:.1%} |" in note
    low, high = out["primary"]["interval"]
    assert f"{low:.2f} to {high:.2f}, p = {out['primary']['p']:.3f}" in note
    for k in ("prestige", "conformist", "lamarck"):
        g = out["secondary"][f"{k} minus success"]
        low, high = g["interval"]
        assert (
            f"| {g['mean']:.2f} | {low:.2f} to {high:.2f} | {g['p']:.3f} | {g['holm']:.3f} |"
        ) in note


def test_every_rule_met_the_same_lists_and_budget():
    raw = json.loads((HERE / "p93.json").read_bytes())
    for r in raw["rows"]:
        assert len(r["trios"]) == len(r["scores"]) == 600
        assert np.shape(r["test"]) == (4, 32)
    # The first generation draws the same random trios for every rule without trial changes.
    for s in range(SEEDS):
        first = {
            json.dumps([r["trios"][:40], r["scores"][:40]])
            for r in raw["rows"]
            if r["seed"] == s and r["rule"] not in ("baldwin", "lamarck")
        }
        assert len(first) == 1
