"""Independently check the paired player audit and its rendered summary."""

import json
import os
from pathlib import Path

import pytest

from pokemon.p100 import ARMS, PLAYERS
from pokemon.p100_report import RESULTS, analyze, article, report


def test_grouped_comparison_counts_the_same_controls_and_uses_real_matches():
    data = json.loads((RESULTS / "p100.json").read_bytes())
    trace = json.loads((RESULTS / "p98-trace.json").read_bytes())
    rows = data["rows"]
    assert analyze(rows) == data["analysis"]
    assert article(data, trace) == (RESULTS / "p100.md").read_text()
    assert {x["run"] for x in rows} == set(range(1, 25))
    for i in range(0, len(rows), 3):
        group = rows[i : i + 3]
        assert [r["arm"] for r in group] == list(ARMS)
        for k in ("trainer", "opponents", "seed", "aiSeed", "search_seed"):
            assert all(r[k] == group[0][k] for r in group)
    wins = {
        p: sum(1 for r in rows if r[p]["winner"] == "p1" and not r[p]["capped"]) for p in PLAYERS
    }
    assert data["analysis"]["totals"] == wins
    effect = data["analysis"]["primary"]
    assert effect["rescues"] - effect["losses"] == wins["search"] - wins["local:p70"]
    assert effect["gain"] == pytest.approx(100 * (wins["search"] - wins["local:p70"]) / 288)
    with pytest.raises(ValueError, match="complete"):
        analyze(rows[:-1])
    rows[0]["position"] = 0
    with pytest.raises(ValueError, match="stage"):
        analyze(rows)


def test_trial_uses_the_run_as_the_uncertainty_unit():
    # Two opposite run outcomes, internally perfectly correlated.
    rows = []
    for j in range(24):
        for b in (8, 15, 22, 29):
            for arm in ARMS:
                r: dict = dict(run=j + 1, arm=arm, position=b)
                for p in PLAYERS:
                    win = (j < 12) == (p == "search")
                    r[p] = dict(
                        winner="p1" if win else "p2", turns=8, capped=False, fallbacks=[0, 0]
                    )
                rows.append(r)
    point = analyze(rows)["primary"]
    assert point["by_run"] == 12 * [100] + 12 * [-100]
    assert point["gain"] == 0 and point["interval"][1] > 30 and not point["advance"]


@pytest.mark.skipif(not os.getenv("P100_ARCHIVE"), reason="Local P100 logs")
def test_fresh_traces_match_the_record():
    assert report(Path(os.environ["P100_ARCHIVE"])) == json.loads(
        (RESULTS / "p100.json").read_bytes()
    )
