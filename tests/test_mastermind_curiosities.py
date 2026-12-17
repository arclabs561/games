"""Check the worked example against the real scoring rule and stored trees."""

import json
from pathlib import Path

from mastermind.curiosities import findings


def test_wrong_guess_and_changed_prior():
    result = findings()
    assert result == json.loads(
        (Path(__file__).parents[1] / "mastermind/results/curiosities.json").read_text()
    )
    assert result["history"] == [
        {"guess": "1123", "remaining": 230},
        {"guess": "1415", "remaining": 39},
        {"guess": "1256", "remaining": 6},
    ]
    assert result["remaining"] == ["1364", "1634", "1661", "2453", "3155", "6116"]
    assert result["replies"] == [[2, 0], [1, 1], [3, 0], [0, 0], [1, 0], [1, 2]]
    assert result["separating_guesses"] == 58
    assert result["separating_candidates"] == 0
    assert result["guess_changes"] == {"-2": 1, "-1": 12, "0": 1269, "1": 13, "2": 1}
    assert result["totals"] == [5625, 5626]
    assert result["double_5343_totals"] == [5631, 5630]
    # Weight 1½ is halfway between the uniform and double-weight totals.
    left, right = (
        a + b for a, b in zip(result["totals"], result["double_5343_totals"], strict=True)
    )
    assert left == right
