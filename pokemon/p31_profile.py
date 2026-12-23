"""Profile a fixed P31 discovery replay outside the selection budget."""

import argparse
import gzip
import json
import random
import subprocess
import time
from collections import Counter
from pathlib import Path

import numpy as np

from pokemon.emerald_probe import WORKER
from pokemon.overnight import ask, atomic
from pokemon.p31_gp import kernels, propose
from pokemon.scale_audit import verify


def replay(folder, sim, out):
    teams = json.loads((folder / "pool-1.json").read_bytes())
    with gzip.open(folder / "panels-1.gz") as f:
        panels = json.load(f)
    with gzip.open(folder / "1-gp.jsonl.gz") as f:
        records = [json.loads(next(f)) for _ in range(64)]
    path = out / "worker.cpuprofile"
    durations = []
    with subprocess.Popen(
        [
            "node",
            "--cpu-prof",
            "--cpu-prof-dir=" + str(out.resolve()),
            "--cpu-prof-name=" + path.name,
            str(WORKER),
            str(sim.resolve()),
        ],
        text=True,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
    ) as proc:
        for i, j, expected in records:
            tick = time.perf_counter()
            result = ask(proc, dict(team=teams[i], ladder=panels[j]))
            durations.append(time.perf_counter() - tick)
            verify(result == expected, "Battle replay mismatch")
    profile = json.loads(path.read_bytes())
    frames = {n["id"]: n["callFrame"] for n in profile["nodes"]}
    samples = Counter()
    sources = Counter()
    for i in profile["samples"]:
        frame = frames[i]
        source = frame["url"].split("/")[-1] or "runtime"
        samples[source + " " + (frame["functionName"] or "(anonymous)")] += 1
        sources[source] += 1
    result = json.loads((folder / "1-gp.json").read_bytes())
    rng = random.Random("P31-search-1")
    assert [4 * i for i in rng.sample(range(128), 16)] == result["initial"]
    clock = time.perf_counter()
    graphs = kernels(teams)
    build = time.perf_counter() - clock
    times = []
    for b, batch in enumerate(result["batches"]):
        n = 16 + 4 * b
        tick = time.perf_counter()
        ids, _ = propose("gp", rng, graphs, result["seen"][:n], result["scores"][:n], len(teams))
        times.append(time.perf_counter() - tick)
        verify(ids == batch["ids"], "Acquisition replay mismatch")
    return dict(
        games=sum(len(x[2]) for x in records),
        paths=len(records),
        turns=sum(r["turn"] for x in records for r in x[2]),
        seconds=sum(durations),
        first=durations[0],
        samples=len(profile["samples"]),
        sources=sources.most_common(12),
        frames=samples.most_common(18),
        kernelSeconds=build,
        batches=len(times),
        proposalMS=(1000 * np.quantile(times, [0.5, 0.95])).tolist(),
        node=subprocess.check_output(["node", "--version"], text=True).strip(),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("folder", "sim", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir()
    atomic(args.out / "summary.json", replay(args.folder, args.sim, args.out))
