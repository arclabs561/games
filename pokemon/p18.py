"""Matched Open Level search and cross-play. See experiments/plans/P18.md."""

import argparse
import gzip
import random
import signal
import socket
import subprocess
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from pathlib import Path

import numpy as np

from pokemon.emerald_probe import WORKER, identity, schedule
from pokemon.emerald_streak import Streak
from pokemon.overnight import HERE, ask, atomic, dump, revision, seed
from pokemon.p18_builds import Builds
from pokemon.p18_clusters import analyze
from pokemon.p18_search import Search
from pokemon.scale_audit import verify

ARMS = ("random", "simple", "structured")
CAP = 180000
LEVEL = 100
STAGES = (8, 8, 16, 32)


def spread(delta):
    a = np.array(delta, dtype=float)
    rng = np.random.default_rng(0)
    n, m = a.shape
    draws = []
    for _ in range(100):
        sample = a[rng.integers(n, size=(100, n))].mean(axis=1)
        draws.extend(
            np.take_along_axis(sample, rng.integers(m, size=(100, m)), axis=1).mean(axis=1)
        )
    return dict(
        difference=float(a.mean()),
        interval=np.quantile(draws, [0.025, 0.975]).tolist(),
        paired=a.mean(axis=1).tolist(),
        detectable=float(2.8 * a.mean(axis=1).std(ddof=1) / n**0.5),
    )


def strip(team):
    return [{k: v for k, v in m.items() if not k.startswith("_")} for m in team]


class Fleet:
    def __init__(self, stack, sim, out, n):
        self.procs = [
            stack.enter_context(
                subprocess.Popen(
                    ["node", str(WORKER), str(sim.resolve())],
                    stdin=subprocess.PIPE,
                    stdout=subprocess.PIPE,
                    text=True,
                )
            )
            for _ in range(n)
        ]
        self.pool = stack.enter_context(ThreadPoolExecutor(n))
        self.out = out
        self.log = stack.enter_context(gzip.open(out / "races.jsonl.gz", "xt", compresslevel=1))
        self.games = self.caps = 0

    def play(self, label, entries, panel):
        if self.games + len(entries) * len(panel) > CAP or (self.out / "STOP").exists():
            raise RuntimeError("Budget or STOP")
        jobs = [dict(**e, team=strip(t), program=p) for t, p in entries for e in panel]
        flat = [None] * len(jobs)

        def work(i):
            ids = list(range(i, len(jobs), len(self.procs)))
            for start in range(0, len(ids), 32):
                keys = ids[start : start + 32]
                replies = ask(self.procs[i], dict(games=[jobs[k] for k in keys]))
                for k, b in zip(keys, replies, strict=True):
                    verify(b["winner"] in ("p1", "p2", "") and b["commands"], "bad battle")
                    flat[k] = [
                        int(b["winner"] == "p1" and not b["capped"]),
                        b["commands"][0][0],
                        b["capped"],
                        b["turn"],
                    ]

        list(self.pool.map(work, range(len(self.procs))))
        self.games += len(flat)
        self.caps += sum(int(v[2]) for v in flat if v is not None)
        rows = [flat[i : i + len(panel)] for i in range(0, len(flat), len(panel))]
        print(dump(dict(label=label, entries=entries, panel=panel, rows=rows)), file=self.log)
        return rows


def race(entries, panel, play, rng):
    order = list(range(64))
    rng.shuffle(order)
    tie = {k: i for i, k in enumerate(order)}
    scores = [0] * 64
    eliminated = []
    offset = 0
    first = [[] for _ in entries]
    for stage, n in enumerate(STAGES):
        rows = play(stage, [entries[i] for i in order], panel[offset : offset + n])
        for i, row in zip(order, rows, strict=True):
            wins = [b[0] for b in row]
            scores[i] += sum(wins)
            if not stage:
                first[i] = wins
        order.sort(key=lambda i: (-scores[i], tie[i]))
        if stage < 3:
            half = len(order) // 2
            eliminated = order[half:] + eliminated
            order = order[:half]
        offset += n
    return order + eliminated, scores, first


def search(box, tower, fleet, out):
    frozen = []
    hard = []
    for s in range(1, 6):
        methods = {a: Search(box, s, a) for a in ARMS}
        founders = methods["random"].initial(s)
        for gen in range(1, 9):
            panel = schedule(tower, f"P18-train-{s}-{gen}", 64)
            losses = Counter()
            for a, method in methods.items():
                entries = founders if gen == 1 else method.next()
                verify(
                    len(entries) == 64 and len(set(map(method.key, entries))) == 64, "population"
                )

                def play(stage, group, cases, s=s, a=a, gen=gen):
                    return fleet.play([s, a, gen, stage], group, cases)

                order, scores, first = race(
                    entries, panel, play, random.Random(f"P18-tie-{s}-{gen}")
                )
                method.update(entries, order, scores, first, panel[:8])
                for i, values in enumerate(zip(*first, strict=True)):
                    losses[i] += len(values) - sum(values)
            hard.extend((v, panel[i]) for i, v in losses.items())
            fleet.log.flush()
            record = dict(
                seed=s,
                generation=gen,
                games=fleet.games,
                caps=fleet.caps,
                methods={
                    a: dict(best=m.best, history=m.history, retained=m.retained)
                    for a, m in methods.items()
                },
            )
            atomic(out / f"seed-{s}-gen-{gen}.json", record)
            print(s, gen, fleet.games, flush=True)
        for a, m in methods.items():
            assert m.best is not None
            entry = dict(
                seed=s, arm=a, **m.best, history=m.history, accepted=m.accepted, rejected=m.rejected
            )
            if a == "structured":
                entry["explanation"] = m.model.explain(entry["team"], entry["program"], m.previous)
            frozen.append(entry)
    stress = [
        dict(
            e, seed=seed(f"P18-hard-{i}"), aiSeed=random.Random(f"P18-hard-ai-{i}").getrandbits(32)
        )
        for i, (_, e) in enumerate(sorted(hard, key=lambda x: -x[0])[:32])
    ]
    atomic(out / "frozen.json", dict(runs=frozen, stress=stress))
    return frozen, stress


def block_panel(tower):
    rng = random.Random("P18-block")
    return [
        dict(trainer=t, rival=team, seed=seed(f"P18-block-{b}-{j}"), aiSeed=rng.getrandbits(32))
        for b in range(32)
        for j, (t, team) in enumerate(tower.block(rng, 49))
    ]


def test_finalists(tower, fleet, runs, hard):
    test = schedule(tower, "P18-test", 256)
    blocks = block_panel(tower)
    profiles = []
    for i, r in enumerate(runs):
        controllers = {f["arm"]: f["program"] for f in runs if f["seed"] == r["seed"]}
        controllers["base"] = ()
        validation = fleet.play(["test", i], [(r["team"], p) for p in controllers.values()], test)
        results = {k: [v[0] for v in row] for k, row in zip(controllers, validation, strict=True)}
        r["wins"] = sum(results[r["arm"]])
        r["base"] = sum(results["base"])
        r["cross"] = {a: sum(results[a]) for a in ARMS}
        own = (r["team"], r["program"])
        sweeps = fleet.play(["blocks", i], [own, (r["team"], ())], blocks)
        r["blocks"], r["base_blocks"] = [
            sum(all(v[0] for v in x[j : j + 7]) for j in range(0, 224, 7)) for x in sweeps
        ]
        r["stress"] = sum(v[0] for v in fleet.play(["hard", i], [own], hard)[0])
        profiles.append(
            dict(
                seed=r["seed"],
                arm=r["arm"],
                team=r["team"],
                program=r["program"],
                outcomes=results[r["arm"]],
                base_outcomes=results["base"],
                openings=[v[1] for v in validation[ARMS.index(r["arm"])]],
            )
        )
    rates = {a: np.array([p["outcomes"] for p in profiles if p["arm"] == a]) for a in ARMS}
    return {a: spread(rates["structured"] - rates[a]) for a in ARMS[:2]}, analyze(profiles)


def run(root, sim, out, n):
    start = time.monotonic()
    out.mkdir()
    status = dict(
        status="running",
        workers=n,
        host=socket.gethostname(),
        cost=0,
        stop=str(out / "STOP"),
        revision=revision(HERE),
    )
    atomic(out / "status.json", status)
    try:
        tower = Streak(root)
        tower.open_level = LEVEL
        manifest = dict(
            **status,
            source=revision(root),
            engine=identity(sim)["compiled"],
            sim=revision(sim),
            level=LEVEL,
            arms=ARMS,
        )
        atomic(out / "manifest.json", manifest)
        with ExitStack() as stack:
            box = stack.enter_context(Builds(sim, LEVEL))
            fleet = Fleet(stack, sim, out, n)
            frozen, hard = search(box, tower, fleet, out)
            comparisons, clusters = test_finalists(tower, fleet, frozen, hard)
            verify(fleet.games == 120 * 1280 + 15 * (256 * 4 + 224 * 2 + 32), "budget mismatch")
        result = dict(
            runs=frozen,
            comparisons=comparisons,
            clusters=clusters,
            games=fleet.games,
            caps=fleet.caps,
            seconds=time.monotonic() - start,
            **{k: v for k, v in manifest.items() if k not in ("host", "stop", "status")},
        )
        atomic(out / "results.json", result)
        status.update(status="completed", games=fleet.games)
    except BaseException as exc:
        status.update(status="failed", error=str(exc))
        raise
    finally:
        atomic(out / "status.json", status)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "sim", "out"):
        p.add_argument("--" + k, type=Path, required=True)
    p.add_argument("--workers", type=int, choices=range(1, 11), default=10)
    args = p.parse_args()

    def timeout(*_):
        raise TimeoutError("P18 deadline")

    signal.signal(signal.SIGALRM, timeout)
    signal.alarm(1200)
    run(args.root, args.sim, args.out, args.workers)
