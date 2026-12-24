"""Compare the same batches on two persistent Node workers, one active at a time."""

import argparse
import hashlib
import json
import math
import os
import platform
import subprocess
import sys
import time
from contextlib import ExitStack
from pathlib import Path

import numpy as np

from pokemon.emerald_probe import schedule
from pokemon.emerald_streak import Streak
from pokemon.frontier_setup import verified_inputs
from pokemon.overnight import HERE, ask, atomic, dump, revision
from pokemon.p41 import Guard
from pokemon.p53_report import read
from pokemon.p55 import digest
from pokemon.p80 import ITEMS, check_batch
from pokemon.scale_audit import verify

FLAGS = {"default": [], "larger": ["--max-semi-space-size=32"]}
WIDTH = 96


def summarize(records, peaks):
    verify(len(records) == 8, "Incomplete benchmark")
    log_ratios = np.log([r["default"] / r["larger"] for r in records])
    draws = np.random.default_rng(82).choice(log_ratios, (10000, 8)).mean(axis=1)
    interval = np.exp(np.quantile(draws, [0.025, 0.975])).tolist()
    ratio = math.exp(float(log_ratios.mean()))
    games = sum(r["games"] for r in records)
    return dict(
        speedup=ratio,
        interval=interval,
        games_per_worker=games,
        games_per_second={label: games / sum(r[label] for r in records) for label in FLAGS},
        peak_mib=peaks,
        adopt=ratio > 1.05 and interval[0] > 1 and peaks["larger"] - peaks["default"] <= 100,
    )


def compare(workers, panels, teams, i):
    verify(len(teams) == WIDTH, "Batch width")
    row = dict(index=i, first="default" if i % 2 == 0 else "larger")
    expected = None
    for label in list(FLAGS)[:: 1 if i % 2 == 0 else -1]:
        worker = workers[label]
        verify(ask(worker, dict(schedules=panels)) == 1, "Panel mismatch")
        start = time.perf_counter()
        data = ask(worker, dict(evaluateTeams=teams, buildAware=True))
        row[label] = time.perf_counter() - start
        check_batch(data, WIDTH, 1)
        verify(expected is None or data == expected, "Runtime altered outcomes")
        expected = data
    assert expected is not None
    row["games"] = sum(r["games"] for r in expected)
    row["caps"] = sum(r["caps"] for r in expected)
    row["scores_sha256"] = hashlib.sha256(dump(expected).encode()).hexdigest()
    return row


def run(deps, prior, out):
    start = time.monotonic()
    out.mkdir()
    root, sim, engine = verified_inputs(deps)
    reference = read(prior / "result.json")
    verify(engine == reference["compiled"], "Engine changed")
    setup = read(prior / "presets.json")
    names = sorted(setup)
    packed = (prior / "trios.bin").read_bytes()
    inputs = dict(
        revision=revision(HERE),
        engine=engine,
        flags=FLAGS,
        width=WIDTH,
        node=subprocess.check_output(["node", "-v"], text=True).strip(),
        machine=platform.machine(),
        system=sys.platform,
        presets=digest(prior / "presets.json"),
        trios=digest(prior / "trios.bin"),
        files={
            f: digest(HERE / f)
            for f in [
                "p82.py",
                "emerald_worker.js",
                "emerald_script.js",
                "emerald_player.js",
                "policy_v2.js",
            ]
        },
    )
    atomic(out / "manifest.json", inputs)
    tower = Streak(root)
    records = []
    peaks = {}
    with ExitStack() as stack:
        workers = {
            k: stack.enter_context(
                subprocess.Popen(
                    ["node", *flags, str(HERE / "emerald_worker.js"), str(sim), str(root)],
                    stdin=-1,
                    stdout=-1,
                    text=True,
                )
            )
            for k, flags in FLAGS.items()
        }
        guard = Guard(list(workers.values()), out, 900 - (time.monotonic() - start))
        stack.callback(guard.close)
        for i in range(-1, 8):
            guard.check()
            label = "P82-warmup" if i < 0 else f"P82-bench-{i}"
            panels = [schedule(tower, label, 70, True)]
            teams = []
            for j in range((i + 1) * WIDTH, (i + 2) * WIDTH):
                teams.append(
                    [
                        dict(setup[names[x]], item=item)
                        for x, item in zip(packed[3 * j : 3 * j + 3], ITEMS, strict=True)
                    ]
                )
            row = compare(workers, panels, teams, i)
            if i < 0:
                inputs["warmup"] = row
            else:
                records.append(row)
            atomic(out / "progress.json", dict(records=records))
        for k, w in workers.items():
            assert w.stdin
            w.stdin.close()
            _, status, usage = os.wait4(w.pid, 0)
            w.returncode = os.waitstatus_to_exitcode(status)
            verify(w.returncode == 0, "Worker failed")
            peaks[k] = usage.ru_maxrss / (1024**2 if sys.platform == "darwin" else 1024)
        guard.check()
    report = dict(**inputs, records=records, summary=summarize(records, peaks))
    atomic(out / "report.json", report)
    print(json.dumps(report["summary"]))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("deps", "prior", "out"):
        cli.add_argument("--" + name, required=True, type=Path)
    a = cli.parse_args()
    run(a.deps, a.prior, a.out)
