"""A legal observation cannot distinguish these two different discard consequences."""

import json
from pathlib import Path

from hanabi.hidden_fork import example


def test_same_view_different_discard_ceiling():
    result = example()
    assert result["same_observation"]
    critical, spare = result["worlds"]
    assert critical == {
        "slot_card": "G5",
        "critical": True,
        "before25": True,
        "after25": False,
        "after24": True,
    }
    assert spare == {
        "slot_card": "Y1",
        "critical": False,
        "before25": True,
        "after25": True,
        "after24": True,
    }
    assert result == json.loads(
        (Path(__file__).parents[1] / "hanabi/results/hidden-fork.json").read_text()
    )
