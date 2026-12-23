import json
import subprocess
from pathlib import Path

import pytest

from tests.frontier_paths import SHOWDOWN_ROOT

ROOT = Path(__file__).resolve().parents[1]
SIM = SHOWDOWN_ROOT


@pytest.mark.skipif(not SIM.exists(), reason="Pinned Showdown required")
def test_oracle_matrix_and_future_seed_independence():
    def mon(name, moves):
        return dict(species=name, level=100, moves=moves)

    request = dict(
        team=[mon("Starmie", ["Surf", "Thunderbolt"]), mon("Snorlax", ["Strength"])],
        rival=[mon("Golem", ["Earthquake"]), mon("Gyarados", ["Surf"])],
        depth=1,
        samples=2,
        seed=[1, 2, 3, 4],
        program=[],
    )
    requests = [request, dict(request, seed=[99, 88, 77, 66]), dict(request, depth=2)]
    proc = subprocess.run(
        ["node", str(ROOT / "pokemon/p19_oracle.js"), str(SIM)],
        input="".join(json.dumps(r) + "\n" for r in requests),
        capture_output=True,
        text=True,
        check=True,
        timeout=30,
    )
    first, repeat, deep = map(json.loads, proc.stdout.splitlines())
    assert first == repeat
    assert first["actions"] == ["move 1", "move 2", "switch 2"]
    assert first["replies"] == ["move 1", "switch 2"]
    assert len(first["matrix"]) == 3
    assert all(len(row) == 2 for row in first["matrix"])
    worst = list(map(min, first["matrix"]))
    assert first["choice"] == first["actions"][worst.index(max(worst))]
    assert first["nodes"] == 12
    assert deep["nodes"] > first["nodes"]
    assert deep["choice"] in deep["actions"]
