import json
from pathlib import Path
from statistics import mean

import pytest


def test_recorded_p80_result_matches_paired_streaks():
    result = json.loads((Path(__file__).parents[1] / "pokemon/results/p80.json").read_bytes())
    scores = result["scores"]
    primary = result["summary"]["primary"]
    assert len(scores) == 129 and all(len(row) == 1024 for row in scores)
    differences = [a - b for a, b in zip(scores[0], scores[128], strict=True)]
    assert mean(differences) == pytest.approx(primary["mean"])
    assert [
        sum(v > 0 for v in differences),
        sum(v == 0 for v in differences),
        sum(v < 0 for v in differences),
    ] == [439, 218, 367]
    assert primary["advance"] is (
        primary["mean"] > 1 and primary["interval"][0] > 0 and primary["p"] < 0.05
    )
    ranked = result["summary"]["ranked"]
    assert ranked[0]["index"] == max(range(129), key=lambda i: mean(scores[i])) == 0
    assert [m["species"] for m in result["teams"][0]] == ["Metagross", "Latios", "Ursaring"]
    for row in ranked:
        values = scores[row["index"]]
        assert row["mean"] == mean(values)
        assert row["silver"]["wins"] == sum(v >= 35 for v in values)
        assert row["gold"]["wins"] == sum(v >= 70 for v in values)
    assert sum(c["starts"] for c in result["totals"].values()) == 1819400
    assert sum(c["games"] for c in result["totals"].values()) == 20379111
