"""P10 integration checks using deterministic win vectors, no simulator jobs."""

import io
import json
from concurrent.futures import Future

from pokemon.ecology_run import Evolution, order
from pokemon.overnight import Box, Runner


def test_original_draw_order_even_after_prior_sort():
    assert order(["C", "A", "B"], {"A": 9, "C": 9, "B": 7}, {"A": 0, "B": 1, "C": 2}) == [
        "A",
        "C",
        "B",
    ]


def test_compact_wire_preserves_team_and_foe_order(monkeypatch):
    class Immediate:
        def submit(self, fn, proc, msg):
            returned = Future()
            returned.set_result(
                [
                    [[msg["games"][i]["foe"][0], False] for i in entry["indices"]]
                    for entry in msg["race"]
                ]
            )
            return returned

    job = Runner.__new__(Runner)
    monkeypatch.setattr(job, "check", lambda *_: None)
    job.ecology = True
    job.state = {"games": 0, "capped": 0}
    job.box = Box.__new__(Box)
    monkeypatch.setattr(job.box, "materialize", lambda g, b: (g, {}))
    job.n = 12
    job.procs = [None] * job.n
    job.work = Immediate()
    job.prefix = "fixture"
    job.log = io.StringIO()
    for n, m in zip((64, 32, 16, 8, 2), (15, 31, 62, 125, 196), strict=True):
        result = job.play([("a", "b", "c", "damage")] * n, [[i] for i in range(m)], "1-1-0")
        assert result == [list(range(m))] * n


def test_complete_pair_with_fake_scores(tmp_path, monkeypatch):
    import os
    from pathlib import Path

    import pytest

    root = Path(os.environ.get("POKEEMERALD_SOURCE", "/tmp/frontier-pret"))
    if not root.exists():
        pytest.skip("Requires pinned Emerald sources")
    job = Evolution.__new__(Evolution)
    job.box = Box(root, True)
    job.out = tmp_path
    job.state = {"history": [], "games": 0}
    job.prefix = "offline-integration"
    job.journal = io.StringIO()
    job.log = io.StringIO()
    job.frozen = []
    monkeypatch.setattr(job, "show", lambda *_: None)

    def play(teams, opps, label):
        job.state["games"] += len(teams) * len(opps)
        return [[(i + j) % 2 for j in range(len(opps))] for i in range(len(teams))]

    monkeypatch.setattr(job, "play", play)
    job.train(1, 3)
    assert job.state["games"] == 3 * 2 * 3944
    records = list(map(json.loads, job.journal.getvalue().splitlines()))
    assert [r["arm"] for r in records] == ["evolution", "control"] * 3
    assert all(len(r["births"]) == 32 for r in records)
    assert sum(c["pairs"] for c in job.siblings.values()) == 8
    assert json.loads((tmp_path / "finalists.json").read_text()) == [
        [r["champion"] for r in records[-2:]]
    ]
