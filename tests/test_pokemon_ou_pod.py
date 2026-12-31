"""A plan on a rented machine runs while nobody looks, so what it does with failures matters."""

import json
import sys

import pytest

from pokemon.ou.pod import run

# Stands in for Python on the rented machine: training adds a row and a save, a match prints what it was asked.
FAKE = """#!{python}
import json, sys
from pathlib import Path
a = sys.argv[1:]
if "pokemon.ou.train" in a:
    folder, teams, until, *more = a[a.index("pokemon.ou.train") + 1:]
    if "keep=bad" in more:
        sys.exit("no such setting")
    with Path(folder, "log.jsonl").open("a") as f:
        print(json.dumps(dict(minutes=float(until), told=more)), file=f)
    Path(folder, f"net-{{round(float(until)):05}}.pt").touch()
else:
    print(json.dumps(a[a.index("pokemon.ou.pod.match") + 1:]))
"""


@pytest.fixture
def machine(tmp_path, monkeypatch):
    python = tmp_path / "python"
    python.write_text(FAKE.format(python=sys.executable))
    python.chmod(0o755)
    start = tmp_path / "start"
    start.mkdir()
    (start / "net-00038.pt").touch()
    (start / "log.jsonl").write_text('{"minutes": 20.0}\n{"minutes": 38.0}\n')
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(sys, "executable", str(python))

    def go(**plan):
        (tmp_path / "plan.json").write_text(json.dumps(plan))
        monkeypatch.setattr(sys, "argv", ["run", "plan.json", "teams.json", "field.json", "15"])
        run.main()

    return go


def told(name):
    return json.loads(open(f"run-{name}/log.jsonl").read().splitlines()[-1])


def test_each_run_goes_on_from_its_source_and_may_use_an_earlier_one(machine, capsys):
    machine(
        minutes=30,
        runs={
            "rival": {"from": "start", "set": ["past=1", "foe=start/net-00038.pt"]},
            "wiser": {"from": "start", "set": ["past=0.25", "foe={rival}"]},
            "later": {"from": "wiser", "set": []},
        },
        matches=[["wiser", "rival", 2000, 7], ["later", "start/net-00038.pt", 100, 8]],
    )
    assert told("rival") == dict(
        minutes=68.0, told=["threads=15", "past=1", "foe=start/net-00038.pt"]
    )
    assert told("wiser") == dict(
        minutes=68.0, told=["threads=15", "past=0.25", "foe=run-rival/net-00068.pt"]
    )
    assert told("later")["minutes"] == 98.0
    out = capsys.readouterr().out.splitlines()
    assert out[-1] == "all done"
    first = ["field.json", "2000", "run-wiser/net-00068.pt", "run-rival/net-00068.pt", "7"]
    assert json.loads(out[-3].split(" ", 1)[1]) == first
    assert json.loads(out[-2].split(" ", 1)[1])[2:4] == [
        "run-later/net-00098.pt",
        "start/net-00038.pt",
    ]
    # The source stays as it was, for the next run that starts from it.
    assert len(open("start/log.jsonl").read().splitlines()) == 2


def test_a_run_that_fails_does_not_stop_the_plan_or_enter_a_match(machine, capsys):
    machine(
        minutes=30,
        runs={
            "bad": {"from": "start", "set": ["keep=bad"]},
            "good": {"from": "start", "set": []},
            # The failed run's folder still holds the save that it started from.
            "misled": {"from": "start", "set": ["past=1", "foe={bad}"]},
        },
        matches=[["bad", "good", 10, 1], ["good", "start/net-00038.pt", 10, 2]],
    )
    out = capsys.readouterr().out.splitlines()
    assert out[0].startswith("bad failed") and out[1].startswith("good ended")
    assert [x.split()[0] for x in out[2:]] == ["misled", "good-net-00038", "all"]
