"""Independent solver checks for the explicit twenty-solution certificate."""

import json
from pathlib import Path

from drive_ya_nuts.classes import count_rings
from drive_ya_nuts.difficulty import solutions
from drive_ya_nuts.twenty import NUTS, findings


def test_twenty_certificate():
    result = findings()
    assert result == json.loads(
        (Path(__file__).parents[1] / "drive_ya_nuts/twenty.json").read_text()
    )
    assert len(result["rings"]) == 20
    assert count_rings(NUTS, 6) == solutions(list(NUTS)) == 20
    assert len({tuple(r) for r in result["rings"]}) == 20
    assert all(sorted(r) == list(range(7)) for r in result["rings"])
    assert result["center_counts"] == [0, 3, 3, 3, 4, 3, 4]
    assert result["before_3"] == [2, 4, 6]
    assert result["after_4"] == [1, 3, 5]
    assert result["orbit_size"] == 360
    assert result["stabilizer"] == [[1, 2, 3, 4, 5, 6], [4, 5, 6, 1, 2, 3]]
