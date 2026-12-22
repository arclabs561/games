"""Paired P12 Tower pilot. Every phase owns its own opponents and battle seeds."""

import argparse
import hashlib
import random
import signal
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from pathlib import Path

import numpy as np

from pokemon.overnight import HERE, SHOWDOWN_COMMIT, ask, atomic, revision
from pokemon.p12_panel import TowerPanel
from pokemon.p12_sampling import FairBox
from pokemon.p12_search import ARMS, ROUNDS, Population, race
from pokemon.race_store import Store
from pokemon.scale_bench import Fleet as ArchiveFleet
from pokemon.scale_bench import player
from pokemon.scale_run import source

CAP = 1320960


def pin():
    paths = [
        *HERE.glob("p12_*.py"),
        HERE / "p12_worker.js",
        HERE / "tower_catalog.py",
        HERE / "emerald_pool.py",
        HERE.parent / "experiments/plans/P12.md",
    ]
    return source() | {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}


class Fleet(ArchiveFleet):
    """Keep the paired simulator protocol but launch the zero-PP-Up worker."""

    def __init__(self, sim, box, opponents, n, stack):
        if revision(sim) != SHOWDOWN_COMMIT or not 1 <= n <= 16:
            raise ValueError("Simulator or worker count")
        self.box = box
        self.n = n
        self.checked = set()
        self.procs = [
            stack.enter_context(
                subprocess.Popen(
                    ["node", str(HERE / "p12_worker.js"), str(sim.resolve()), "--p10"],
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


class Grid:
    """Coalesce only identical ordered teams at identical panel indices in one call."""

    def __init__(self, fleet, panel, label):
        self.fleet = fleet
        self.label = label
        self.panel = panel
        self.traces = []
        self.logical = self.actual = 0
        roster = [dict(custom=team, policy="damage") for _, team in panel]
        for proc in fleet.procs:
            if ask(proc, dict(opponents=roster)) != len(panel):
                raise RuntimeError("Failed to install panel")

    def play(self, teams, start, n):
        if start < 0 or n <= 0 or start + n > len(self.panel):
            raise ValueError("Panel bounds")
        unique = list(dict.fromkeys(teams))
        index = {t: i for i, t in enumerate(unique)}
        indices = [index[t] for t in teams]
        label = f"{self.label}-round-{start}"
        rows, loads = self.fleet.play(unique, list(range(start, start + n)), label, "64")
        for row in rows:
            if len(row) != n:
                raise ValueError("Incomplete grid")
            for i, b in enumerate(row):
                if (
                    b[2] not in ("p1", "p2", "")
                    or b[0] != int(b[2] == ("p1" if i % 4 < 2 else "p2"))
                    or (b[1] and b[2])
                ):
                    raise ValueError("Inconsistent side or cap")
        self.logical += len(teams) * n
        self.actual += len(unique) * n
        self.traces.append(
            dict(
                teams=unique,
                indices=indices,
                label=label,
                start=start,
                n=n,
                results=rows,
                loads=loads,
            )
        )
        return [rows[i] for i in indices]


def evaluate(grid, teams):
    names = list(teams)
    games = grid.play([teams[a] for a in names], 0, len(grid.panel))
    return {
        a: dict(
            team=teams[a],
            wins=sum(b[0] for b in row),
            caps=sum(b[1] for b in row),
            losses=sum(bool(b[2]) and not b[0] for b in row),
            games=len(row),
        )
        for a, row in zip(names, games, strict=True)
    }


def rerank(grid, champions):
    count = len(champions[ARMS[0]])
    rows = grid.play([t for a in ARMS for t in champions[a]], 0, len(grid.panel))
    ties = list(range(count))
    random.Random(grid.label + "-tie").shuffle(ties)
    winners = {}
    for j, a in enumerate(ARMS):
        best = max(ties, key=lambda i: sum(b[0] for b in rows[j * count + i]))
        winners[a] = champions[a][best]
    return winners


def summary(trials):
    diffs = np.array([(r["guided"]["wins"] - r["evolution"]["wins"]) / 1024 for r in trials])
    interval = np.percentile(
        np.random.default_rng(0).choice(diffs, (10000, len(diffs))).mean(axis=1), [2.5, 97.5]
    )
    return dict(
        validation=trials,
        paired=diffs.tolist(),
        mean=float(diffs.mean()),
        interval=interval.tolist(),
        rates={a: sum(r[a]["wins"] for r in trials) / (1024 * len(trials)) for a in ARMS},
    )


def run(args):
    args.out.mkdir()
    start = time.monotonic()
    code = pin()
    atomic(
        args.out / "manifest.json",
        dict(
            source=code,
            revision=revision(HERE),
            sim=revision(args.sim),
            emerald=revision(args.root),
            workers=args.workers,
            cap=CAP,
        ),
    )
    store = Store(args.out / "checkpoints")
    box = FairBox(args.root)
    panel = TowerPanel(args.root)
    step = logical = actual = 0
    frozen = []
    trials = []
    with ExitStack() as stack:
        fleet = Fleet(args.sim, box, [], args.workers, stack)

        def begin(label, n):
            if (args.out / "STOP").exists() or pin() != code:
                raise RuntimeError("Stop requested or code changed")
            rng = random.Random(label + "-panel")
            return Grid(fleet, [panel.draw(rng) for _ in range(n)], label)

        def save(grid, phase, **data):
            nonlocal step, logical, actual
            step += 1
            logical += grid.logical
            actual += grid.actual
            state = dict(
                step=step,
                phase=phase,
                logical=logical,
                simulated=actual,
                elapsed=time.monotonic() - start,
                frozen=frozen,
            )
            store.commit(
                step,
                state,
                dict(phase=phase, label=grid.label, panel=grid.panel, traces=grid.traces, **data),
            )
            atomic(args.out / "progress.json", state)

        for s in range(1, 6):
            pops = {a: Population() for a in ARMS}
            champions = {a: [] for a in ARMS}
            for gen in range(1, 21):
                label = f"P12-search-{s}-{gen}"
                grid = begin(label, sum(ROUNDS))
                arms = race(box, pops, label, grid.play)
                for a in ARMS:
                    champions[a].append(arms[a]["champion"])
                save(grid, "selection", arms=arms)
            grid = begin(f"P12-rerank-{s}", 256)
            frozen.append(rerank(grid, champions))
            save(grid, "rerank", champions=champions)
        atomic(args.out / "finalists.json", frozen)
        for s, teams in enumerate(frozen, 1):
            grid = begin(f"P12-validation-{s}", 1024)
            trials.append(evaluate(grid, teams))
            save(grid, "validation", scores=trials[-1])
    if logical != CAP or actual > CAP or pin() != code:
        raise RuntimeError("Budget or source mismatch")
    atomic(
        args.out / "results.json",
        dict(
            **summary(trials),
            logical=logical,
            simulated=actual,
            saved=logical - actual,
            elapsed=time.monotonic() - start,
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("root", "sim", "out"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--workers", type=int, choices=range(1, 15), default=14)
    args = parser.parse_args()

    def timeout(*_):
        raise TimeoutError("P12 wall limit")

    signal.signal(signal.SIGALRM, timeout)
    signal.alarm(7200)
    run(args)
