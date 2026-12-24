"""Matched order comparisons using the exact P80 builds and simulator."""

import argparse
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, contextmanager
from itertools import permutations
from pathlib import Path
from queue import Queue

from pokemon.emerald_probe import schedule
from pokemon.emerald_streak import Streak
from pokemon.frontier_setup import verified_inputs
from pokemon.overnight import HERE, ask, atomic, revision
from pokemon.p41 import Guard
from pokemon.p53_report import read
from pokemon.p55 import digest
from pokemon.p80 import FIELD, check_batch, ordered_batches, stamp
from pokemon.scale_audit import verify

ORDERS = tuple(permutations(range(3)))


def variants(team):
    verify(len(team) == 3 and len({m["species"] for m in team}) == 3, "Expected three species")
    return [[team[i] for i in order] for order in ORDERS]


def inputs(deps):
    root, sim, engine = verified_inputs(deps)
    prior = read(HERE / "results/p80.json")
    verify(engine == prior["compiled"], "Engine drift")
    files = prior["files"]
    verify(all(digest(HERE / f) == sha for f, sha in files.items()), "P80 source drift")
    return Streak(root), root, sim, prior


@contextmanager
def farm(root, sim, out, workers, seconds):
    verify(1 <= workers <= 14, "Worker limit")
    with ExitStack() as stack:
        pool = stack.enter_context(ThreadPoolExecutor(workers))
        nodes = []
        guard = Guard(nodes, out, seconds)
        stack.callback(guard.close)
        available = Queue()
        for _ in range(workers):
            proc = stack.enter_context(
                subprocess.Popen(
                    ["node", str(HERE / "emerald_worker.js"), str(sim), str(root)],
                    stdin=subprocess.PIPE,
                    stdout=subprocess.PIPE,
                    text=True,
                )
            )
            nodes.append(proc)
            available.put(proc)

        def evaluate(parties, panels):
            guard.check()
            worker = available.get()
            try:
                verify(ask(worker, dict(schedules=panels)) == len(panels), "Schedule count")
                rows = []
                for i in range(0, len(parties), 96):
                    guard.check()
                    rows.extend(
                        ask(worker, dict(evaluateTeams=parties[i : i + 96], buildAware=True))
                    )
                check_batch(rows, len(parties), len(panels))
                return rows
            finally:
                available.put(worker)

        yield pool, evaluate, guard


def live_counts(data):
    from pokemon.gallery_login import STORE

    atomic(STORE / "census-progress.json", dict(data, updated=int(time.time())))


def run(deps, out, workers, live):
    out.mkdir(exist_ok=True)
    manifest = out / "orders-manifest.json"
    tower, root, sim, prior = inputs(deps)
    meta = (
        read(manifest)
        if manifest.exists()
        else dict(started=int(time.time()), revision=revision(HERE))
    )
    meta.update(source=digest(HERE / "p81_orders.py"), reference=digest(HERE / "results/p80.json"))
    stamp(manifest, meta)
    teams = variants(prior["teams"][0])
    totals: dict = dict(field=FIELD * 6, screened=FIELD, games=0, total=256 * 6, done=0, stage="orders")

    def notify():
        if live:
            live_counts(totals)
        atomic(out / "status.json", totals)

    notify()
    with farm(root, sim, out, workers, meta["started"] + 72 * 3600 - time.time()) as (
        pool,
        evaluate,
        guard,
    ):

        def play(i):
            guard.check()
            path = out / f"orders-{i}.json"
            panels = [schedule(tower, f"P81-orders-{i}", 70, True)]
            stamp(out / f"orders-{i}-schedule.json", panels)
            rows = read(path) if path.exists() else evaluate(teams, panels)
            check_batch(rows, 6, 1)
            stamp(path, rows)
            return rows

        scores = [[] for _ in teams]
        caps = 0
        for batch in ordered_batches(pool, play, range(256), workers):
            for target, row in zip(scores, batch, strict=True):
                target.extend(row["lengths"])
                totals["games"] += row["games"]
                totals["done"] += 1
                caps += row["caps"]
            notify()
        guard.check()
    result = dict(**meta, teams=teams, scores=scores, caps=caps, games=totals["games"])
    stamp(out / "orders.json", result)
    stamp(HERE / "results/p81-orders.json", result)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--deps", type=Path, required=True)
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument("--workers", type=int, default=12)
    cli.add_argument("--live", action="store_true")
    args = cli.parse_args()
    run(args.deps, args.out, args.workers, args.live)
