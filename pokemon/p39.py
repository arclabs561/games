"""Replay P38 choices with common battle randomness for each pair."""

import argparse
import gzip
import json
import random
import signal
import time
from contextlib import ExitStack
from pathlib import Path

from pokemon.emerald_probe import identity
from pokemon.overnight import HERE, ask, atomic, dump, revision, seed
from pokemon.p18 import Fleet
from pokemon.scale_audit import verify


def changes(d):
    return [
        (i, j, a, b)
        for i, row in enumerate(d["scout"])
        for j, b in enumerate(row)
        if (a := d["blind"][i][j // 32]) != b
    ]


def jobs(d, case):
    i, j, a, b = case
    for k in range(16):
        name = f"P39-{i}-{j}-{k}"
        opponent = dict(d["foes"][j], seed=seed(name), aiSeed=random.Random(name).getrandbits(32))
        for choice in (a, b):
            yield dict(opponent, team=d["teams"][4 * i + choice])


def run(sim, out):
    start = time.monotonic()
    d = json.loads((HERE / "results/p38.json").read_bytes())
    cases = changes(d)
    engine = identity(sim)
    verify(len(cases) == 3022 and engine == d["engine"], "engine or decision drift")
    out.mkdir()
    meta = dict(revision=revision(HERE), workers=15, cost=0, engine=engine, cases=cases)
    atomic(out / "manifest.json", meta)
    with ExitStack() as stack:
        fleet = Fleet(stack, sim, out, 15)

        def stop():
            for proc in fleet.procs:
                if proc.poll() is None:
                    proc.terminate()

        stack.callback(stop)

        def work(k):
            count = caps = 0
            with gzip.open(out / f"worker-{k}.gz", "xt", compresslevel=1) as log:
                for index in range(k, len(cases), 15):
                    if (out / "STOP").exists():
                        raise RuntimeError("STOP")
                    replies = ask(fleet.procs[k], dict(games=list(jobs(d, cases[index]))))
                    verify(
                        len(replies) == 32
                        and all(r["winner"] in ("p1", "p2", "") and r["commands"] for r in replies),
                        "bad batch",
                    )
                    print(dump([index, replies]), file=log)
                    count += len(replies)
                    caps += sum(b["capped"] for b in replies)
                    if count % 512 == 0:
                        atomic(out / f"progress-{k}.json", dict(games=count, caps=caps))
            return count, caps

        counts = list(fleet.pool.map(work, range(15)))
    games = sum(n for n, _ in counts)
    verify(games == 96704, "budget")
    atomic(
        out / "finished.json",
        dict(games=games, caps=sum(c for _, c in counts), seconds=time.monotonic() - start),
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("sim", "out"):
        cli.add_argument("--" + name, type=Path, required=True)
    args = cli.parse_args()

    def deadline(*_):
        raise TimeoutError("P39 deadline")

    signal.signal(signal.SIGALRM, deadline)
    signal.alarm(900)
    run(args.sim, args.out)
