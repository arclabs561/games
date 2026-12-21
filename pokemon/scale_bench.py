"""Time the same selection grid under multiple schedules with complete trace checks."""

import argparse
import hashlib
import json
import os
import random
import signal
import statistics
import subprocess
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from pathlib import Path

from pokemon.overnight import HERE, ROUNDS, SHOWDOWN_COMMIT, Box, Runner, ask, dump, revision, seed
from pokemon.race_schedule import assignments


def player(box, t, block=-1):
    return dict(custom=[box.materialize(g, block)[0] for g in t[:3]], policy=t[3])


class Fleet:
    abort_workers = Runner.abort_workers
    check = Runner.check

    def __init__(self, sim, box, opponents, n, stack):
        if revision(sim) != SHOWDOWN_COMMIT or not 1 <= n <= 16:
            raise ValueError("Simulator or worker count")
        self.box = box
        self.n = n
        self.checked = set()
        self.procs = [
            stack.enter_context(
                subprocess.Popen(
                    ["node", str(HERE / "dome.js"), str(sim.resolve()), "--p10"],
                    stdin=subprocess.PIPE,
                    stdout=subprocess.PIPE,
                    text=True,
                )
            )
            for _ in range(n)
        ]
        self.threads = stack.enter_context(ThreadPoolExecutor(n))
        stack.callback(self.abort_workers)
        self.check(opponents, -1)
        roster = [player(box, t) for t in opponents]

        def init(proc):
            if ask(proc, dict(expanded=box.stock)) != 209 or ask(
                proc, dict(opponents=roster)
            ) != len(roster):
                raise RuntimeError("Worker initialization failed")

        list(self.threads.map(init, self.procs))

    def play(self, teams, opps, label, schedule, block=-1):
        self.check(teams, block)
        builds = [player(self.box, t, block) for t in teams]
        games = [
            dict(opponent=o, flip=(i // 2) % 2, seed=seed(f"{label}-{i}"))
            for i, o in enumerate(opps)
        ]
        total = len(games) * len(teams)
        # A common queue lets the next available worker take the next piece.
        pieces = self.n if schedule == "static" else (total + int(schedule) - 1) // int(schedule)
        pending = deque(assignments(len(teams), len(games), pieces))
        results = [[None] * len(games) for _ in teams]

        def consume(proc):
            load = 0
            while True:
                try:
                    entries = pending.popleft()
                except IndexError:
                    break
                if not entries:
                    break
                subset = {}
                calls = []
                for i, indices in entries:
                    calls.append(
                        dict(
                            **builds[i],
                            indices=[subset.setdefault(j, len(subset)) for j in indices],
                        )
                    )
                rows = ask(proc, dict(games=[games[j] for j in subset], race=calls))
                for (i, indices), row in zip(entries, rows, strict=True):
                    for j, b in zip(indices, row, strict=True):
                        results[i][j] = b
                        load += 1
                if schedule == "static":
                    break
            return load

        loads = list(self.threads.map(consume, self.procs))
        if sum(loads) != total or any(b is None for row in results for b in row):
            raise RuntimeError("Incomplete or repeated assignment")
        return results, loads


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for flag in ("root", "sim", "out"):
        p.add_argument("--" + flag, required=True, type=Path)
    args = p.parse_args()
    if args.out.exists():
        p.error("Use a new file")
    signal.alarm(600)
    box = Box(args.root, True)
    rng = random.Random("P11-benchmark")
    teams = [box.draw(rng, i % 2 == 0) for i in range(64)]
    opponents = [box.draw(rng, i % 3 != 0) for i in range(80)]
    matchups = [rng.choices(range(80), k=n) for n in ROUNDS]
    measurements: list[dict] = []
    reference = None
    for n in (12, 14, 16):
        start = time.perf_counter()
        with ExitStack() as stack:
            fleet = Fleet(args.sim, box, opponents, n, stack)
            fleet.play(teams, list(range(15)), "P11-warm", "static")
            warm = time.perf_counter() - start
            for repeat in range(3):
                for kind in ("static", "16", "32") if repeat % 2 == 0 else ("32", "16", "static"):
                    t = time.perf_counter()
                    results = []
                    loads = []
                    for r, opps in enumerate(matchups):
                        batch, load = fleet.play(teams[: 64 >> r], opps, f"P11-speed-{r}", kind)
                        results.append(batch)
                        loads.append(load)
                    elapsed = time.perf_counter() - t
                    digest = hashlib.sha256(dump(results).encode()).hexdigest()
                    if reference is None:
                        reference = digest
                    if digest != reference:
                        raise RuntimeError("Trace divergence")
                    measurements.append(
                        dict(
                            workers=n,
                            schedule=kind,
                            repeat=repeat,
                            seconds=elapsed,
                            rate=3944 / elapsed,
                            warmup_and_start=warm,
                            worker_loads=loads,
                            load=os.getloadavg(),
                        )
                    )
                    print(n, kind, repeat, round(3944 / elapsed), flush=True)
    choices: list[dict] = []
    for n in (12, 14, 16):
        for k in ("static", "16", "32"):
            rates = [m["rate"] for m in measurements if m["workers"] == n and m["schedule"] == k]
            choices.append(
                dict(workers=n, schedule=k, median=statistics.median(rates), rates=rates)
            )
    fastest = max((c for c in choices if c["workers"] > 12), key=lambda c: c["median"])
    with args.out.open("x") as f:
        json.dump(
            dict(
                revision=revision(HERE),
                choices=choices,
                fastest=fastest,
                trace=reference,
                measurements=measurements,
            ),
            f,
            indent=2,
        )
        f.write("\n")


if __name__ == "__main__":
    main()
