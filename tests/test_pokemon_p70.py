import json
from pathlib import Path

import pytest

from pokemon.p70 import summarize


def rows():
    return [
        dict(
            i=i,
            old=dict(lengths=[1] * 8, games=16, caps=0),
            corrected=dict(lengths=[2] * 8, games=24, caps=0),
        )
        for i in range(210)
    ]


def test_shared_schedule_unit_and_score_direction():
    result = summarize(rows())
    assert result["difference"] == 1 and result["interval"] == [1, 1]
    assert result["p"] == 2 / 256
    assert result["better"] == 1680 and result["by_team"]["better"] == 210
    assert result["games"] == 210 * 40


def test_caps_and_duplicate_indices_fail():
    data = rows()
    data[0]["old"]["games"] += 1
    with pytest.raises(ValueError, match="accounting"):
        summarize(data)
    data = rows()
    data[0]["corrected"]["lengths"][0] = 71
    with pytest.raises(ValueError, match="lengths"):
        summarize(data)
    data = rows()
    data[-1]["i"] = 0
    with pytest.raises(ValueError, match="ordered"):
        summarize(data)


def test_recorded_recount():
    path = Path("pokemon/results/p70.json")
    if not path.exists():
        pytest.skip("Pending frozen-code comparison")
    report = json.loads(path.read_bytes())
    assert summarize(report["rows"]) == report["summary"]
    source = json.loads(Path("pokemon/results/p69.json").read_bytes())
    assert [r["team"] for r in report["rows"]] == [r["builds"][0]["team"] for r in source["rows"]]
