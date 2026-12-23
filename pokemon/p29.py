"""Enumerate nature perturbations around fixed Tower teams."""

import argparse
import copy
import gzip
import json
import random
import signal
import subprocess
from concurrent.futures import ThreadPoolExecutor
from itertools import combinations
from pathlib import Path

import numpy as np

from pokemon.emerald_probe import WORKER, identity
from pokemon.overnight import HERE, ask, atomic, revision
from pokemon.p18_builds import Builds
from pokemon.p20 import ladder, streak
from pokemon.p20_tower import Tower
from pokemon.p24 import starting_teams
from pokemon.p25 import NATURES, analyze


def variants(teams):
    rows = [dict(base=i, slot=None, nature=None, team=t) for i, t in enumerate(teams)]
    for base, team in enumerate(teams):
        choices = [
            (a, b, na, nb)
            for a, b in combinations(range(3), 2)
            for na in NATURES
            if na != team[a]["nature"]
            for nb in NATURES
            if nb != team[b]["nature"]
        ]
        for a, b, na, nb in random.Random(f"P29-{base}").sample(choices, 24):
            child = copy.deepcopy(team)
            child[a]["nature"], child[b]["nature"] = na, nb
            rows.append(dict(base=base, edits=[[a, na], [b, nb]], team=child))
    return rows


def interactions(rows, single):
    originals = single["rows"][:6]
    for a, b in zip(rows[:6], originals, strict=True):
        if a["team"] != b["team"] or a["lengths"] != b["lengths"]:
            raise ValueError("Original replay mismatch")
    lookup = {(r["base"], r["slot"], r["nature"]): r for r in single["rows"][6:]}
    analyze(rows)
    for row in rows[6:]:
        baseline = np.array(originals[row["base"]]["lengths"])
        separate = [
            np.array(lookup[row["base"], slot, nature]["lengths"]) for slot, nature in row["edits"]
        ]
        values = np.array(row["lengths"]) - separate[0] - separate[1] + baseline
        row["interaction"] = float(values.mean())
        row["interactionPaths"] = values.tolist()
    return rows[6:]


def run(root, sim, out):
    out.mkdir()
    ref, donors = starting_teams()
    rows = variants([ref, *donors])
    with Builds(sim, 100) as box:
        if not all(box.valid([r["team"] for r in rows])):
            raise ValueError("Illegal entrant")
    panels = [ladder(Tower(root, 100), i, prefix="P25") for i in range(8)]
    meta = dict(
        revision=revision(HERE),
        source=revision(root),
        engine=identity(sim),
        level=100,
        workers=5,
        cost=0,
        starts=8,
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
                    for i in range(k, len(rows), 5):
                        lengths = []
                        for j, panel in enumerate(panels):
                            if (out / "STOP").exists():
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

    with ThreadPoolExecutor(5) as pool:
        counts = list(pool.map(work, range(5)))
    atomic(
        out / "results.json",
        dict(
            meta,
            rows=interactions(rows, json.loads((HERE / "results/p25.json").read_bytes())),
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
        raise TimeoutError("P29 deadline")

    signal.signal(signal.SIGALRM, deadline)
    signal.alarm(900)
    run(args.root, args.sim, args.out)
