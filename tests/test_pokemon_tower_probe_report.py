import json
import os
from pathlib import Path

import pytest

from pokemon.emerald_probe import LEADS, paired
from pokemon.tower_probe_report import recount

REPORT = Path(__file__).parents[1] / "pokemon/results/p14.json"


def test_committed_comparisons():
    data = json.loads(REPORT.read_bytes())
    r = data["results"]
    late = r["panels"]["late"]
    total = sum(x["games"] for arm in r["selection"].values() for x in arm["records"])
    assert total + r["screen_saved"] == 7 * 128
    for n in LEADS:
        other = n + " revised"
        assert r["contrasts"][n] == paired(late[n], late[other])
        counts = data["paired_outcomes"][n]
        assert sum(counts.values()) == 1400
        assert counts["both"] + counts["lost"] == sum(late[n])
        assert counts["both"] + counts["gained"] == sum(late[other])
        assert data["teams"][other][0]["moves"] == r["selection"][n]["route"]["moves"]
    for k, streaks in r["panels"]["streak"].items():
        assert len(streaks) == 20
        assert r["symbols"][k]["silver"] == sum(x >= 35 for x in streaks)
        assert r["symbols"][k]["gold"] == sum(x >= 70 for x in streaks)
        total += sum(min(70, x + 1) for x in streaks) + 1400
    assert total == r["games"]


@pytest.mark.skipif(not os.getenv("P14_ARCHIVE"), reason="Requires local battle records")
def test_recount():
    assert recount(Path(os.environ["P14_ARCHIVE"])) == json.loads(REPORT.read_bytes())
