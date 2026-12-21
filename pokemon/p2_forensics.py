"""Replay five archived P2 diagnostics using a built, pinned Showdown dist/sim."""

import importlib.util
import json
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any


def main():
    repo_root = Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(repo_root))
    archive = tempfile.TemporaryDirectory()
    source = Path(archive.name) / "archived.py"
    source.write_bytes(
        subprocess.check_output(
            [
                "git",
                "-C",
                str(repo_root),
                "show",
                "0280805821262f860f96d707d956d3c9b99ca3fc:pokemon/teams_showdown.py",
            ]
        )
    )
    spec = importlib.util.spec_from_file_location("archived", source)
    assert spec and spec.loader
    a: Any = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(a)
    a.DRIVER = repo_root / "pokemon/teams_showdown.js"
    original = a.Battle

    class Trace(original):
        def __init__(self, *args):
            super().__init__(*args)
            self.lines = []

        def line(self, line):
            self.lines.append(line)
            before = self.checks["differ"]
            super().line(line)
            if self.checks["differ"] > before:
                print(json.dumps({"key": self.key, "trace": self.lines}), file=sys.stderr)

    a.Battle = Trace
    root = repo_root / "pokemon/results"
    p = json.loads((root / "p2-provenance.json").read_text())
    keys = {x["key"] for x in p["arms"]["switch"]["flagged_battles"]}
    teams = json.loads((root / "teams-pool.json").read_text())
    jobs = [j for j in a.schedule(teams["teams"], 40, "p2-switch") if j[0] in keys]
    results = a.play(jobs, Path(sys.argv[1]), 40, ("switch", "switch"), 300)
    expected = {x["key"]: x for x in p["arms"]["switch"]["flagged_battles"]}
    for row in results:
        assert row["winner"] == expected[row["key"]]["winner"]
        assert row["checks"] == expected[row["key"]]["checks"]
    assert {r["key"] for r in results} == keys
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
