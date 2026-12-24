"""The batch API preserves baseline behavior and routes explicit battle programs."""

import json
import subprocess

import pytest

from tests.frontier_paths import EMERALD_ROOT, SHOWDOWN_ROOT

pytestmark = pytest.mark.skipif(
    not SHOWDOWN_ROOT.exists() or not EMERALD_ROOT.exists(), reason="Pinned engine required"
)


def worker(messages):
    return subprocess.run(
        ["node", "pokemon/emerald_worker.js", str(SHOWDOWN_ROOT), str(EMERALD_ROOT)],
        input="".join(json.dumps(m) + "\n" for m in messages),
        text=True,
        capture_output=True,
        timeout=60,
    )


def test_batch_program_changes_results_and_empty_matches_baseline():
    team = [dict(species="Dragonite", level=50, moves=["Strength", "Surf"])]
    rival = [
        dict(
            species="Rhydon",
            level=50,
            moves=["Rock Slide"],
            nature="Adamant",
            ability="Rock Head",
            item="",
            evs={"atk": 252, "hp": 252},
        )
    ]
    game = dict(trainer=0, rival=rival, seed=[1, 2, 3, 4], aiSeed=123)
    request = dict(evaluateTeams=[team], buildAware=True)
    result = worker(
        [
            {"schedules": [[game] * 70]},
            request,
            dict(request, programs=[None]),
            dict(request, programs=[[]]),
            dict(request, programs=[[["always", "physical"]]]),
        ]
    )
    assert result.returncode == 0, result.stderr
    records = [json.loads(line) for line in result.stdout.splitlines()]
    assert records[1] == records[2] == records[3]
    assert records[4] != records[1]


@pytest.mark.parametrize("programs", [[], [None, None], "bad", [[["always"]]]])
def test_program_shape_fails_before_simulating(programs):
    result = worker([dict(evaluateTeams=[[]], programs=programs)])
    assert result.returncode != 0
    assert "Programs must match teams" in result.stderr
