import copy
import json
from pathlib import Path

import pytest

from pokemon.p56_ranks import analyze, change, report


def fixture():
    originals = ["WWWW", "LLLL", "DDDD", "DDDD"]
    altered = ["LLLL", "WWWW", "DDDD", "DDDD"]
    rows = [
        dict(
            i=i,
            outcomes={
                k: [[p] * 32 for p in (altered if k == "VG" else originals)]
                for k in ("GG", "VG", "GV", "VV")
            },
        )
        for i in range(64)
    ]
    teams = [dict(i=i, teams=[[dict(species=str(k))] for k in range(4)]) for i in range(64)]
    return dict(rows=rows), dict(rows=teams)


def test_strict_changes_ties_and_both_halves():
    assert change(1, -1) == "reversal"
    assert change(0, -1) == change(1, 0) == "tie_change"
    assert change(0, 0) == change(-1, -3) == "same"
    data, teams = fixture()
    result = analyze(data, teams)["comparisons"][0]
    assert result["comparisons"] == 384
    assert result["reversal"] == result["replicated_reversals"] == 320
    assert result["disjoint_leaders"] == 64
    assert result["tie_change"] == 0


def test_duplicate_collapse_and_replay_consistency():
    data, teams = fixture()
    for r in teams["rows"]:
        r["teams"][3] = copy.deepcopy(r["teams"][2])
    result = analyze(data, teams)
    assert result["duplicate_instances"] == 64
    assert result["comparisons"][0]["comparisons"] == 192
    data["rows"][0]["outcomes"]["GG"][3][0] = "WWWW"
    with pytest.raises(ValueError, match="Duplicate"):
        analyze(data, teams)


def test_recorded_ranks_and_worked_example():
    result = report()
    stored = json.loads(Path("pokemon/results/p56-ranks.json").read_bytes())
    assert result == stored
    assert result["distinct_instances"] == 233
    a = result["comparisons"][0]
    assert (a["reversal"], a["replicated_reversals"], a["tie_change"]) == (20, 5, 12)
    example = a["example"]
    assert example["run"] == 17 and example["indices"] == [0, 3]
    assert example["scores"] == [[180, 160], [180, 200]]
    assert example["halves"] == [[14, -2], [6, -18]]
