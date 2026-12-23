"""Compare within-path and across-path performance on one fixed specimen pool."""

import argparse
import json
import random
import subprocess
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

from pokemon.frontier_setup import verified_inputs
from pokemon.overnight import HERE, ask, atomic, revision
from pokemon.p41 import Guard
from pokemon.p49 import POINTS, breed, initial, lineup, rank
from pokemon.scale_audit import verify
from pokemon.teams_showdown import seed


def train(proc, pools, i, guard):
    a, b = pools

    def stream(label):
        return random.Random(f"P50-{i}-{label}")

    left = initial(a, stream("left"))
    right = initial(b, stream("right"))
    mutations, replies = stream("mutation"), stream("response")
    history = []
    for epoch in range(1, 101):
        guard.check()
        games = [
            dict(
                gen=3,
                team=lineup(a, t),
                rival=lineup(b, u),
                seed=seed(f"P50-train-{i}-{epoch}-{j}"),
            )
            for t in left
            for j, u in enumerate(right)
        ]
        results = ask(proc, dict(games=games))
        verify(len(results) == 36 and all(len(p) == 2 for p in results), "Epoch incomplete")
        p = [sum(POINTS[v] for v in pair) for pair in results]
        x = rank(left, [sum(p[k : k + 6]) for k in range(0, 36, 6)])
        y = rank(right, [24 - sum(p[k::6]) for k in range(6)])
        history.append(dict(teams=left, rivals=right, results=results, winner=left[x[0]]))
        left = breed(left, x, a, mutations)
        right = breed(right, y, b, replies, True)
    return history


def summarize(rows):
    verify([r["run"] for r in rows] == list(range(32)), "Missing paths")
    points = []
    changes = []
    finals = set()
    for row in rows:
        path = row["path"]
        verify(len(path) == 20, "Missing checkpoints")
        totals = []
        for t in path:
            verify(len(t["games"]) == 5 and all(len(p) == 2 for p in t["games"]), "Missing games")
            totals.append(sum(POINTS[v] for pair in t["games"] for v in pair) / 20)
        points.append(totals)
        changes.append(
            sum(a["team"] != b["team"] for a, b in zip(path[:-1], path[1:], strict=True))
        )
        finals.add(tuple(path[-1]["team"]))
    a = np.array(points)
    start, end = a[:, :10].mean(axis=1), a[:, 10:].mean(axis=1)
    diff = end - start
    draws = np.random.default_rng(50).choice(diff, size=(10000, 32)).mean(axis=1)
    return dict(
        ensemble=a.mean(axis=0).tolist(),
        early=start.tolist(),
        late=end.tolist(),
        mean_early=float(start.mean()),
        mean_late=float(end.mean()),
        gain=float(diff.mean()),
        interval=np.quantile(draws, [0.025, 0.975]).tolist(),
        range=[float(end.min()), float(end.max())],
        correlation=float(spearmanr(start, end).statistic)
        if np.ptp(start) and np.ptp(end)
        else None,
        distinct=len(finals),
        changes=changes,
        points=points,
    )


def run(deps, out):
    out.mkdir()
    start = time.monotonic()
    _, sim, compiled = verified_inputs(deps)
    source = dict(revision=revision(HERE), compiled=compiled)
    atomic(out / "manifest.json", source)
    targets = [
        r["teams"]["evolved"]
        for r in json.loads((HERE / "results/p46.json").read_bytes())["rows"]
        if r["generation"] == 3
    ]
    verify(len(targets) == 5, "Wrong panel")
    try:
        with ExitStack() as stack:
            workers = [
                stack.enter_context(
                    subprocess.Popen(
                        ["node", str(HERE / "p49.js"), str(sim)],
                        stdin=subprocess.PIPE,
                        stdout=subprocess.PIPE,
                        text=True,
                    )
                )
                for _ in range(12)
            ]
            pool = stack.enter_context(ThreadPoolExecutor(12))
            guard = Guard(workers, out, 1800)
            stack.callback(guard.close)
            pools = [ask(workers[0], dict(pool=True, gen=3, seed=50000, phase=p)) for p in [1, 2]]
            atomic(out / "pools.json", pools)
            for phase in ["train", "test"]:
                atomic(out / "status.json", dict(phase=phase))

                def batch(k, phase=phase):
                    try:
                        proc = workers[k]
                        for i in range(k, 32, 12):
                            guard.check()
                            path = out / f"train-{i}.json"
                            if phase == "train":
                                atomic(path, train(proc, pools, i, guard))
                            else:
                                log = json.loads(path.read_bytes())
                                checkpoints = []
                                for epoch in range(5, 101, 5):
                                    guard.check()
                                    team = log[epoch - 1]["winner"]
                                    jobs = [
                                        dict(
                                            gen=3,
                                            team=lineup(pools[0], team),
                                            rival=t,
                                            seed=seed(f"P50-test-{i}-{epoch}-{j}"),
                                        )
                                        for j, t in enumerate(targets)
                                    ]
                                    checkpoints.append(
                                        dict(team=team, games=ask(proc, dict(games=jobs)))
                                    )
                                counts = Counter(
                                    v for item in log for pair in item["results"] for v in pair
                                )
                                atomic(
                                    out / f"test-{i}.json",
                                    dict(run=i, path=checkpoints, training=dict(counts)),
                                )
                    except Exception:
                        guard.reason = "P50 batch failed"
                        raise

                list(pool.map(batch, range(12)))
                guard.check()
        rows = [json.loads((out / f"test-{i}.json").read_bytes()) for i in range(32)]
        atomic(
            out / "results.json",
            dict(**source, pools=pools, rows=rows, summary=summarize(rows), games=236800),
        )
        atomic(out / "status.json", dict(phase="complete", seconds=time.monotonic() - start))
    except BaseException as e:
        atomic(out / "status.json", dict(phase="failed", reason=str(e)))
        raise


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--deps", type=Path, required=True)
    cli.add_argument("--out", type=Path, required=True)
    args = cli.parse_args()
    run(args.deps, args.out)
