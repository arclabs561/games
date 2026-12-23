"""Enumerate nature perturbations around fixed Tower teams."""

import argparse
import copy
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
from pokemon.p24 import starting_teams

NATURES = (
    "Hardy Lonely Brave Adamant Naughty Bold Docile Relaxed Impish Lax "
    "Timid Hasty Serious Jolly Naive Modest Mild Quiet Bashful Rash "
    "Calm Gentle Sassy Careful Quirky"
).split()


def variants(teams):
    rows = [dict(base=i, slot=None, nature=None, team=t) for i, t in enumerate(teams)]
    for i, team in enumerate(teams):
        for slot, mon in enumerate(team):
            for nature in NATURES:
                if nature != mon["nature"]:
                    child = copy.deepcopy(team)
                    child[slot]["nature"] = nature
                    rows.append(dict(base=i, slot=slot, nature=nature, team=child))
    return rows


def analyze(rows):
    base = np.asarray([r["lengths"] for r in rows[:6]])
    means = base.mean(axis=1)
    n = len(rows[0]["lengths"])
    indices = np.random.default_rng(0).integers(0, n, (2000, n))
    for r in rows:
        delta = np.asarray(r["lengths"]) - base[r["base"]]
        r.update(
            mean=float(np.mean(r["lengths"])),
            difference=float(delta.mean()),
            interval=np.quantile(delta[indices].mean(axis=1), [0.025, 0.975]).tolist(),
        )
        peers = np.delete(means, r["base"])
        r.update(
            rankBefore=1 + int((peers > means[r["base"]]).sum()),
            rankAfter=1 + int((peers > r["mean"]).sum()),
        )
    return rows


def run(root, sim, out):
    out.mkdir()
    ref, donors = starting_teams()
    rows = variants([ref, *donors])
    evaluate(root, sim, out, rows, "P25", 8, analyze)


def evaluate(root, sim, out, rows, prefix, starts, summary, *, workers=6):
    with Builds(sim, 100) as box:
        if not all(box.valid([r["team"] for r in rows])):
            raise ValueError("Illegal entrant")
    tower = Tower(root, 100)
    panels = [ladder(tower, i, prefix=prefix) for i in range(starts)]
    meta = dict(
        revision=revision(HERE),
        source=revision(root),
        engine=identity(sim),
        level=100,
        workers=workers,
        cost=0,
        starts=starts,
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
                    for i in range(k, len(rows), workers):
                        lengths = []
                        for j, panel in enumerate(panels):
                            if (out / "STOP").exists() or (
                                prefix
                                in ("P35-test", "P36-test", "P37-test", "P38-streak", "P40-streak")
                                and (out.parent / "STOP").exists()
                            ):
                                raise RuntimeError("STOP")
                            played = ask(proc, dict(ladder=panel, team=rows[i]["team"]))
                            lengths.append(streak(played))
                            count += len(played)
                            caps += sum(b["capped"] for b in played)
                            print(json.dumps([i, j, played]), file=log)
                        rows[i]["lengths"] = lengths
                        atomic(out / f"progress-{k}.json", dict(last=i, games=count))
            finally:
                proc.terminate()
        return count, caps

    with ThreadPoolExecutor(workers) as pool:
        counts = list(pool.map(work, range(workers)))
    atomic(
        out / "results.json",
        dict(
            meta,
            rows=summary(rows),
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
        raise TimeoutError("P25 deadline")

    signal.signal(signal.SIGALRM, deadline)
    signal.alarm(900)
    run(args.root, args.sim, args.out)
