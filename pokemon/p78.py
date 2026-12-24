"""Replay the frozen P76 finalists against independent shared trainer lists."""

import argparse
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from pathlib import Path
from queue import Queue

from pokemon.emerald_probe import schedule
from pokemon.emerald_streak import Streak
from pokemon.frontier_setup import verified_inputs
from pokemon.overnight import HERE, atomic, revision
from pokemon.p41 import Guard
from pokemon.p53_report import read
from pokemon.p55 import digest
from pokemon.p74 import evaluate
from pokemon.scale_audit import verify


def run(deps, out):
    out.mkdir()
    start = time.monotonic()
    try:
        root, sim, engine = verified_inputs(deps)
        files = {f: digest(HERE / f) for f in ("results/p76.json", "p78.py")}
        prior = read(HERE / "results/p76.json")
        files.update(prior["files"])
        verify(
            engine == prior["compiled"] and all(digest(HERE / f) == h for f, h in files.items()),
            "Source drift",
        )
        entries = [dict(team=r["team"], program=None) for r in prior["finalists"]]
        verify(len(entries) == 56, "Expected 56 finalists")
        manifest = dict(revision=revision(HERE), files=files, compiled=engine, workers=14)
        atomic(out / "manifest.json", manifest)
        tower = Streak(root)
        with ExitStack() as stack:
            workers = [
                stack.enter_context(
                    subprocess.Popen(
                        ["node", str(HERE / "emerald_worker.js"), str(sim), str(root)],
                        stdin=subprocess.PIPE,
                        stdout=subprocess.PIPE,
                        text=True,
                    )
                )
                for _ in range(14)
            ]
            available = Queue()
            for w in workers:
                available.put(w)
            pool = stack.enter_context(ThreadPoolExecutor(14))
            guard = Guard(workers, out, 1200 - (time.monotonic() - start))
            stack.callback(guard.close)

            def play(i):
                guard.check()
                panel = schedule(tower, f"P78-test-{i}", 70, True)
                atomic(out / f"list-{i}.json", panel)
                worker = available.get()
                try:
                    results, counts = evaluate(worker, [panel], entries)
                finally:
                    available.put(worker)
                record = dict(i=i, scores=[r[0] for r in results], **counts)
                atomic(out / f"scores-{i}.json", record)
                return record

            rows = []
            for row in pool.map(play, range(200)):
                rows.append(row)
                atomic(out / "status.json", dict(done=len(rows), elapsed=time.monotonic() - start))
        totals = {k: sum(r[k] for r in rows) for k in ("games", "caps", "starts", "requested")}
        verify(totals["requested"] == 11200 and totals["games"] <= 784000, "Budget")
        verify(all(digest(HERE / f) == h for f, h in files.items()), "Source drift")
        seconds = time.monotonic() - start
        atomic(out / "raw.json", dict(**manifest, totals=totals, rows=rows, seconds=seconds))
        atomic(out / "status.json", dict(stage="complete", seconds=seconds, **totals))
    except BaseException as error:
        atomic(out / "status.json", dict(stage="failed", reason=str(error)))
        raise


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--deps", required=True, type=Path)
    cli.add_argument("--out", required=True, type=Path)
    args = cli.parse_args()
    run(args.deps, args.out)
