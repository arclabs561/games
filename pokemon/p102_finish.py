"""Finish interrupted P102 cases with the same games spread over available workers."""

import argparse
import json
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from pathlib import Path
from queue import Queue

from pokemon import p102
from pokemon.emerald_streak import Streak
from pokemon.frontier_setup import verified_inputs
from pokemon.overnight import HERE, atomic, revision
from pokemon.p41 import Guard
from pokemon.p55 import digest
from pokemon.scale_audit import verify


def finish(source, out, deps, workers):
    def read(name):
        return json.loads((source / name).read_bytes())

    verify(
        read("status.json")["stage"] == "interrupted" and 1 <= workers <= 16,
        "Require stopped runner and worker limit",
    )
    meta = read("manifest.json")
    root, sim, engine = verified_inputs(deps)
    verify(
        meta["config"] == dict(engine=engine, files={f: digest(HERE / f) for f in p102.FILES}),
        "Inputs changed",
    )
    slots, tower = p102.field(), Streak(root)
    out.mkdir()
    atomic(out / "manifest.json", meta)
    remaining = []
    spent = 0
    for i in range(p102.N):
        row = p102.case(i, slots, tower)
        token = p102.stamp([p102.stamp(meta), row])
        name = f"case-{i:03}.json"
        if not (source / name).exists():
            remaining.append((row, token, name))
            continue
        saved = read(name)
        data = saved["item"]
        verify(
            saved["sha256"] == p102.stamp(data) and data["input"] == token, "Checkpoint mismatch"
        )
        spent += len(data["result"]) + len(data["follow"])
        atomic(out / name, saved)
    ceiling = spent + 2 * len(remaining) * 2526 + 4
    verify(ceiling <= 646656, "No room for partial replays")
    atomic(
        out / "resume.json",
        dict(
            revision=revision(HERE),
            script=digest(Path(__file__)),
            replayed=[r["i"] for r, _, _ in remaining],
            ceiling=ceiling,
            workers=workers,
        ),
    )
    deadline = meta["started"] + p102.LIMIT
    with ExitStack() as stack:
        pool = Queue()
        processes = []
        for _ in range(workers):
            p = subprocess.Popen(
                ["node", str(p102.WORKER), str(sim), str(root)],
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                text=True,
            )
            processes.append(p)
            stack.callback(p.wait)
            stack.callback(p.terminate)
            pool.put(p)
        executor = stack.enter_context(ThreadPoolExecutor(workers))
        guard = Guard(processes, out, deadline - time.time())
        stack.callback(guard.close)

        def batch(games):
            proc = pool.get()
            try:
                return p102.play(proc, games, guard)
            finally:
                pool.put(proc)

        def parallel(games):
            runs = []
            for result in executor.map(batch, [games[i : i + 8] for i in range(0, len(games), 8)]):
                runs.append(result)
                atomic(
                    out / "progress.json",
                    dict(case=row["i"], battles=sum(map(len, runs)), requested=len(games)),
                )
            return "".join(runs)

        for row, token, name in remaining:
            games, grid, _ = p102.jobs(row)
            primary = parallel(games)
            further, _ = p102.probe(row, grid, primary)
            follow = parallel(further)
            item = dict(input=token, result=primary, follow=follow)
            atomic(out / name, dict(item=item, sha256=p102.stamp(item)))
        guard.check()
    p102.run(deps, out, 1)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for flag in ("source", "out", "deps"):
        cli.add_argument("--" + flag, type=Path, required=True)
    cli.add_argument("--workers", type=int, default=16)
    finish(**vars(cli.parse_args()))
