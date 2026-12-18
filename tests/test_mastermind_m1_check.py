"""Check recovered M1 arithmetic and replay its hardest ten-word screen."""

import json

import pytest

from mastermind.fallout3 import likeness_table, most_cracked
from mastermind.m1_check import HERE, findings


def test_archived_primary():
    result = findings()
    saved = json.loads((HERE / "m1-primary.json").read_text())
    evidence = json.loads((HERE / "m1-primary-evidence.json").read_text())
    original = evidence["primary_reported"]["h_common"]
    # Only the bootstrap resamples. Both runs must recover the published interval.
    interval = [original["low"], original["high"]]
    for run in (result, saved):
        bounds = run.pop("bootstrap_95")
        assert bounds == pytest.approx(interval, rel=0, abs=0.003)
        assert [round(x, 2) for x in bounds] == [0.85, 1.33]
    assert result == saved
    assert result["difference_points"] == pytest.approx(1.089)
    assert [a["percent"] for a in result["arms"]] == pytest.approx([92.850, 93.939, 93.783, 94.746])


def test_archived_hardest_screen():
    evidence = json.loads((HERE / "m1-primary-evidence.json").read_text())
    hardest = evidence["hardest_common_10"]
    assert max(most_cracked(likeness_table(hardest["screen"]), 4)) == hardest["cracked"] == 6
