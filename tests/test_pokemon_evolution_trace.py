"""Verify duplicate tickets, selection replay and one-change comparisons."""

import json
import os
from copy import deepcopy
from pathlib import Path

import pytest

from pokemon.evolution_trace import Admission, analyze, battle_key, replay, summarize
from pokemon.p98_report import RESULTS


def load():
    return json.loads((RESULTS / "p98-trace.json").read_bytes())


def test_stat_equivalence_preserves_move_order_and_genetics():
    row = json.loads((RESULTS / "p98.json").read_bytes())["rows"][0]
    original: dict = dict(row, program=None)
    b = deepcopy(original)
    m = b["team"][0]
    m["evs"]["hp"] ^= 1
    assert battle_key(original) == battle_key(b)
    gate = Admission([], original, max_variants=2)
    assert gate.consider(b) == "same_stats"
    m["moves"].reverse()
    assert battle_key(original) != battle_key(b)
    assert gate.consider(b) == "accepted"
    m["ivs"]["atk"] ^= 1
    assert gate.consider(b) == "lineup_limit"
    b["team"].reverse()
    b["stats"].reverse()
    assert gate.consider(b) == "accepted"


def test_retest_cannot_see_the_other_twelve_lists():
    practice = dict(ids=list(range(4)), scores={str(i): [4 - i, 3] for i in range(4)}, winner=0)
    panel = [[i] * 16 for i in range(4)]
    original = replay(practice, panel, 1)[0]
    assert original["4"]["id"] == 3 and original["2"]["id"] == 1
    panel[0][4:] = [70] * 12
    changed = replay(practice, panel, 1)[0]
    assert changed["score"] == 70
    assert original["4"] == changed["4"] and original["2"] == changed["2"]


def test_trace_totals_recover_the_observed_duplicates_and_close_calls():
    trace = load()
    for arm, records in trace["records"].items():
        assert len(records) == 24
        assert summarize(records) == trace["arms"][arm]
        assert sum(trace["arms"][arm]["screening"].values()) == 24 * 45
    r = trace["records"]["mixed"][22]
    example = next(d for d in r["duplicates"] if len(d["setups"]) == 3)
    assert example["team"] == ["Armaldo", "Ursaring", "Poochyena"]
    assert example["streaks"] == [9, 15]
    assert [a[0]["spe"] for a in example["evs"]] == [252, 253, 252]
    assert (
        trace["narrower"]
        == sum(
            m["rounds"][-1]["lineups"] < s["rounds"][-1]["lineups"]
            for m, s in zip(trace["records"]["mixed"], trace["records"]["standard"], strict=True)
        )
        == 24
    )
    assert trace["arms"]["mixed"]["direct"]["moveset"]["lower"] == 8


@pytest.mark.skipif(not os.getenv("P98_ARCHIVE"), reason="Local frozen P98 generations")
def test_recount_from_frozen_search():
    assert json.loads(json.dumps(analyze(Path(os.environ["P98_ARCHIVE"])))) == load()
