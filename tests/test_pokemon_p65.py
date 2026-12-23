import json
from pathlib import Path

import pytest

from pokemon.p65 import breed, founders, summarize


def previous():
    pop = founders(7)
    for p in pop:
        p["s"] = "W" * 256
    return {a: pop for a in ["guided", "random"]}


def test_matched_active_loci_and_frozen_crossovers():
    parents = previous()
    for p in parents["guided"]:
        p["genes"] = [0] * 10
    patch = [
        {"immune": 0, "finish": 0},
        {"immune": 4, "finish": 4},
        {"immune": 0, "finish": 3},
        {"heal": 1, "setup": 4},
    ]
    for seed in range(32):
        pops = breed(seed, 1, parents, patch)
        for a, b in zip(pops["guided"][2:], pops["random"][2:], strict=True):
            assert a["mask"] == b["mask"]
            assert a["changed"] == b["changed"]
            for p in [a, b]:
                assert len(p["edits"]) == 2
                assert (
                    sum(x != y for x, y in zip(p["inherited"], p["genes"], strict=True))
                    == p["changed"]
                )
                assert all(0 <= x <= 4 for x in p["genes"])
        assert pops["guided"][2]["changed"] == pops["random"][2]["changed"] == 0
        assert pops["guided"][3]["changed"] == pops["random"][3]["changed"] == 2


def test_summary_direction_and_missing_runs():
    rows = [dict(i=i, test=dict(random="L" * 512, guided="W" * 512)) for i in range(16)]
    result = summarize(rows)
    assert result["difference"] == 1 and result["interval"] == [1, 1]
    assert result["p"] == 2 / 65536 and result["advance"]
    with pytest.raises(ValueError):
        summarize(rows[:-1])


def test_recorded_recount():
    path = Path("pokemon/results/p65.json")
    if not path.exists():
        pytest.skip("Run pending")
    data = json.loads(path.read_bytes())
    assert summarize(data["rows"]) == data["summary"]
    assert data["games"] == 16 * (4 * 12 * 256 + 2 * 512)
    for row in data["rows"]:
        assert row["history"][0]["guided"] == row["history"][0]["random"]
        for stage in row["history"][1:]:
            for a, b in zip(stage["guided"][2:], stage["random"][2:], strict=True):
                assert a["changed"] == b["changed"] and a["mask"] == b["mask"]
