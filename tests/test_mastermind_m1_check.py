"""Check recovered M1 arithmetic and replay its hardest ten-word screen."""

import json

import pytest

from mastermind.fallout3 import likeness_table, most_cracked
from mastermind.m1_check import HERE, findings


def test_archived_primary():
    result = findings()
    assert result == json.loads((HERE / "m1-primary.json").read_text())
    assert result["difference_points"] == pytest.approx(1.089)
    # The fresh bootstrap differs by 0.002 points at the upper endpoint.
    assert result["bootstrap_95"] == pytest.approx([0.849, 1.331], abs=0.003)
    assert [a["percent"] for a in result["arms"]] == pytest.approx([92.850, 93.939, 93.783, 94.746])


def test_archived_hardest_screen():
    evidence = json.loads((HERE / "m1-primary-evidence.json").read_text())
    hardest = evidence["hardest_common_10"]
    assert max(most_cracked(likeness_table(hardest["screen"]), 4)) == hardest["cracked"] == 6
