"""Confirm the secondary P24 candidate on fresh Tower schedules."""

import argparse
import gzip
import json
import signal
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from pokemon.emerald_probe import WORKER, identity
from pokemon.overnight import HERE, ask, atomic, revision
from pokemon.p18_builds import Builds
from pokemon.p20 import ladder, streak
from pokemon.p20_tower import Tower


def analyze(lengths):
    x = np.asarray(lengths)
    if x.shape != (3, 128) or x.min() < 0 or x.max() > 70:
        raise ValueError("Invalid confirmation panel")
    delta = x[2] - x[1]
    boot = np.random.default_rng(0).choice(delta, (10000, 128)).mean(axis=1)
    return dict(
        difference=float(delta.mean()),
        interval=np.quantile(boot, [0.025, 0.975]).tolist(),
        detectable=float(2.8 * delta.std(ddof=1) / np.sqrt(128)),
    )


def run(root, sim, out):
    out.mkdir()
    source = json.loads((HERE / "results/p24.json").read_bytes())
    rows = [dict(team=source["teams"][i]) for i in (0, 1, 3)]
    with Builds(sim, 100) as box:
        if not all(box.valid([r["team"] for r in rows])):
            raise ValueError("Illegal entrant")
    panels = [ladder(Tower(root, 100), i, prefix="P28") for i in range(128)]
    meta = dict(
        revision=revision(HERE),
        source=revision(root),
        engine=identity(sim),
        level=100,
        workers=6,
        cost=0,
        starts=128,
        policy="original",
    )
    atomic(out / "manifest.json", dict(meta, rows=rows))
    with gzip.open(out / "panels.json.gz", "wt") as f:
        json.dump(panels, f)

    def work(k):
        count = caps = 0
        with subprocess.Popen(
            ["node", str(WORKER), str(sim.resolve())],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            text=True,
        ) as proc:
            try:
                with gzip.open(out / f"worker-{k}.jsonl.gz", "wt") as log:
                    for i in range(len(rows)):
                        for j in range(k, 128, 6):
                            panel = panels[j]
                            if (out / "STOP").exists():
                                raise RuntimeError("STOP")
                            played = ask(proc, dict(ladder=panel, team=rows[i]["team"]))
                            rows[i]["lengths"][j] = streak(played)
                            count += len(played)
                            caps += sum(b["capped"] for b in played)
                            print(json.dumps([i, j, played]), file=log)
                        atomic(out / f"progress-{k}.json", dict(last=i, games=count))
            finally:
                proc.terminate()
        return count, caps

    for row in rows:
        row["lengths"] = [-1] * 128
    with ThreadPoolExecutor(6) as pool:
        counts = list(pool.map(work, range(6)))
    atomic(
        out / "results.json",
        dict(
            meta,
            teams=[r["team"] for r in rows],
            lengths=[r["lengths"] for r in rows],
            primary=analyze([r["lengths"] for r in rows]),
            games=sum(c[0] for c in counts),
            caps=sum(c[1] for c in counts),
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "sim", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()

    def deadline(*_):
        raise TimeoutError("P28 deadline")

    signal.signal(signal.SIGALRM, deadline)
    signal.alarm(900)
    run(args.root, args.sim, args.out)
