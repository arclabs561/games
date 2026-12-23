"""Run deterministic Gen III engine fixtures on the pinned simulator."""

import json
import subprocess
from pathlib import Path

import pytest

from pokemon.dome import SHOWDOWN_COMMIT, revision
from tests.frontier_paths import SHOWDOWN_ROOT

SIM = SHOWDOWN_ROOT


@pytest.mark.skipif(not SIM.exists(), reason="Pinned Showdown fixture unavailable")
def test_gen_three_mechanics():
    assert revision(SIM) == SHOWDOWN_COMMIT
    script = Path(__file__).parents[1] / "pokemon/emerald_mechanics.js"
    result = subprocess.run(
        ["node", str(script), str(SIM)], check=True, capture_output=True, text=True, timeout=30
    )
    data = json.loads(result.stdout)
    assert data["passed"] == 14
    assert len(set(data["checks"])) == 14
