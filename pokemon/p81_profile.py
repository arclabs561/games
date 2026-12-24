"""Measure one worker on engineering-only sequences and record V8 hotspots."""

import argparse
import hashlib
import json
import statistics
import subprocess
import time
from collections import Counter
from pathlib import Path

from pokemon.emerald_probe import schedule
from pokemon.emerald_streak import Streak
from pokemon.overnight import HERE, ask, atomic, revision
from pokemon.p80 import ITEMS, check_batch


def run(deps, prior, out, count=128):
    out.mkdir(exist_ok=False)
    presets = json.loads((prior / "presets.json").read_bytes())
    names = sorted(presets)
    data = (prior / "trios.bin").read_bytes()
    teams = [
        [dict(presets[names[x]], item=item) for x, item in zip(data[i : i + 3], ITEMS, strict=True)]
        for i in range(0, count * 3, 3)
    ]
    root = deps / "pokeemerald"
    panels = [schedule(Streak(root), "engineering-profile-orders-1", 70, True)]
    command = [
        "node",
        "--cpu-prof",
        "--cpu-prof-dir=" + str(out.resolve()),
        str(HERE / "emerald_worker.js"),
        str(deps / "showdown/dist/sim"),
        str(root),
    ]
    with subprocess.Popen(command, stdin=-1, stdout=-1, text=True) as worker:
        assert ask(worker, dict(schedules=panels)) == 1
        # Warm the loaded implementation before measuring steady-state throughput.
        ask(worker, dict(evaluateTeams=teams[:4], buildAware=True))
        start = time.perf_counter()
        rows = ask(worker, dict(evaluateTeams=teams, buildAware=True))
        seconds = time.perf_counter() - start
        check_batch(rows, count, 1)
        assert worker.stdin
        worker.stdin.close()
        assert worker.wait(timeout=20) == 0
    (profile,) = out.glob("*.cpuprofile")
    raw = json.loads(profile.read_bytes())
    nodes = {r["id"]: r for r in raw["nodes"]}
    self_time = Counter()
    for sample, elapsed in zip(raw["samples"], raw["timeDeltas"], strict=True):
        frame = nodes[sample]["callFrame"]
        self_time[(frame["functionName"], frame["url"], frame["lineNumber"] + 1)] += elapsed
    elapsed = sum(self_time.values())
    games = sum(r["games"] for r in rows)
    report = dict(
        revision=revision(HERE),
        count=count,
        games=games,
        seconds=seconds,
        games_per_second=games / seconds,
        profile_seconds=elapsed / 1e6,
        hotspots=[
            dict(function=k[0], file=k[1], line=k[2], share=v / elapsed)
            for k, v in self_time.most_common(20)
        ],
    )
    atomic(out / "summary.json", report)
    print(json.dumps(report, indent=2))


def compare(deps, prior, out, baseline, count=128):
    """Alternate old and current workers on identical engineering inputs."""
    out.mkdir(exist_ok=False)
    archive = out / "baseline"
    archive.mkdir()
    for source in HERE.glob("*.js"):
        target = archive / source.name
        if source.name == "emerald_script.js":
            target.write_bytes(
                subprocess.check_output(
                    ["git", "show", baseline + ":pokemon/emerald_script.js"], cwd=HERE
                )
            )
        elif source.name == "emerald_worker.js":
            target.write_bytes(source.read_bytes())
        else:
            target.symlink_to(source.resolve())
    old = archive / "emerald_script.js"
    new = HERE / "emerald_script.js"
    assert old.read_bytes() != new.read_bytes(), "Optimization not present"
    presets = json.loads((prior / "presets.json").read_bytes())
    names = sorted(presets)
    packed = (prior / "trios.bin").read_bytes()
    teams = [
        [
            dict(presets[names[x]], item=item)
            for x, item in zip(packed[i : i + 3], ITEMS, strict=True)
        ]
        for i in range(0, count * 3, 3)
    ]
    root = deps / "pokeemerald"
    records: list[dict] = []
    for repeat in range(2):
        panel = [schedule(Streak(root), f"engineering-P81_PROFILE-{repeat}", 70, True)]
        expected = None
        for label in ["old", "new"] if repeat == 0 else ["new", "old"]:
            script = (archive if label == "old" else HERE) / "emerald_worker.js"
            with subprocess.Popen(
                ["node", str(script), str(deps / "showdown/dist/sim"), str(root)],
                stdin=-1,
                stdout=-1,
                text=True,
            ) as worker:
                assert ask(worker, dict(schedules=panel)) == 1
                ask(worker, dict(evaluateTeams=teams[:16], buildAware=True))
                start = time.perf_counter()
                rows = ask(worker, dict(evaluateTeams=teams, buildAware=True))
                elapsed = time.perf_counter() - start
                check_batch(rows, count, 1)
                assert expected is None or rows == expected, "Changed battle outcomes"
                expected = rows
                records.append(
                    dict(
                        repeat=repeat,
                        version=label,
                        seconds=elapsed,
                        games=sum(r["games"] for r in rows),
                    )
                )
                assert worker.stdin
                worker.stdin.close()
                assert worker.wait(timeout=20) == 0
    ratios = []
    for repeat in range(2):
        r = {x["version"]: x for x in records if x["repeat"] == repeat}
        ratios.append(r["old"]["seconds"] / r["new"]["seconds"])
    report = dict(
        records=records,
        ratios=ratios,
        geometric_speedup=statistics.geometric_mean(ratios),
        old_sha256=hashlib.sha256(old.read_bytes()).hexdigest(),
        new_sha256=hashlib.sha256(new.read_bytes()).hexdigest(),
        exact_rows=count * 2,
        profiles=False,
        warmup=16,
    )
    atomic(out / "comparison.json", report)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--deps", type=Path, required=True)
    p.add_argument("--prior", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--baseline")
    a = p.parse_args()
    if a.baseline:
        compare(a.deps, a.prior, a.out, a.baseline)
    else:
        run(a.deps, a.prior, a.out)
