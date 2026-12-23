"""Matched tests of move memory and equal-cost lead selection."""

import argparse
import itertools
import json
import random
import subprocess
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from pathlib import Path

import numpy as np

from pokemon.emerald_pool import PRET_COMMIT
from pokemon.emerald_probe import WORKER, schedule
from pokemon.emerald_streak import Streak
from pokemon.frontier_setup import verified_inputs
from pokemon.overnight import HERE, ask, atomic, revision
from pokemon.sources import SHOWDOWN_COMMIT
from pokemon.submission import emerald

ORDERS = list(itertools.permutations(range(3)))
ROTATIONS = [0, 3, 4]
N = 256


def candidates(i):
    return random.Random(f"P41-orders-{i}").sample(range(6), 3)


def select(scores, orders):
    return min(orders, key=lambda o: (-scores[o], o))


def won(b):
    return int(not b["capped"] and b["winner"] == "p1")


def finish(path):
    if (
        not 1 <= len(path) <= 70
        or any(not won(b) for b in path[:-1])
        or (len(path) < 70 and won(path[-1]))
    ):
        raise ValueError("Invalid stopping point")
    return sum(map(won, path))


def study(root, proc, tower, i, out):
    recipe = json.loads((HERE / "submissions/emerald.json").read_text())["team"]
    for slot, row in enumerate(recipe):
        row["seed"] = 410000 + 3 * i + slot
    team = emerald(root, recipe)["team"]
    if ask(proc, dict(check=[team])) != 1:
        raise ValueError("Invalid team")
    teams = [[team[k] for k in order] for order in ORDERS]
    random_orders = candidates(i)
    practice = schedule(tower, f"P41-practice-{i}", 42, True)
    panel = practice[21:28] + practice[35:42]
    scores = [None] * 6
    games = caps = 0
    for o in sorted(set(ROTATIONS + random_orders)):
        battles = ask(proc, dict(games=[dict(g, team=teams[o], frontier=True) for g in panel]))
        if len(battles) != 14:
            raise ValueError("Practice budget")
        games += 14
        caps += sum(b["capped"] for b in battles)
        scores[o] = sum(map(won, battles))
    picks = [select(scores, s) for s in [random_orders, ROTATIONS]]
    atomic(out / f"frozen-{i}.json", dict(team=team, scores=scores, picks=picks))
    test = schedule(tower, f"P41-test-{i}", 70, True)
    cache = {}
    lengths = []
    for o, memory in [(0, False), (0, True), (picks[0], False), (picks[1], False)]:
        if (o, memory) not in cache:
            path = ask(proc, dict(streak=test, team=teams[o], remember=memory))
            games += len(path)
            caps += sum(b["capped"] for b in path)
            cache[o, memory] = path
        lengths.append(finish(cache[o, memory]))
    a, b = cache[0, False], cache[0, True]
    changed = any(x["commands"] != y["commands"] for x, y in zip(a, b, strict=False))
    atomic(out / f"paths-{i}.json", list(cache.values()))
    return dict(
        i=i, scores=scores, picks=picks, wins=lengths, games=games, caps=caps, changed=changed
    )


def summarize(rows):
    if [r["i"] for r in rows] != list(range(N)):
        raise ValueError("Missing acquisition")
    for r in rows:
        a, b = candidates(r["i"]), ROTATIONS
        s = r["scores"]
        if len(s) != 6 or any(
            (type(x) is not int or not 0 <= x <= 14) if i in a + b else x is not None
            for i, x in enumerate(s)
        ):
            raise ValueError("Practice results")
        if r["picks"] != [select(s, g) for g in [a, b]]:
            raise ValueError("Selection drift")
        wins = r["wins"]
        if len(wins) != 4 or any(type(x) is not int or not 0 <= x <= 70 for x in wins):
            raise ValueError("Invalid streak")
        seen = {}
        for key, v in zip(
            [(0, False), (0, True), *((j, False) for j in r["picks"])], wins, strict=True
        ):
            if seen.setdefault(key, v) != v:
                raise ValueError("Mismatched duplicate")
        if r["games"] != 14 * len(set(a + b)) + sum(min(70, v + 1) for v in seen.values()):
            raise ValueError("Battle accounting")
    w = np.array([r["wins"] for r in rows])
    results: list[dict] = []
    idx = np.random.default_rng(41).integers(N, size=(10000, N))
    for j in range(2):
        d = w[:, 2 * j + 1] - w[:, 2 * j]
        signs = np.random.default_rng(411 + j).choice([-1, 1], size=(19999, N))
        p = (1 + int((np.abs(signs @ d) >= abs(d.sum())).sum())) / 20000
        results.append(
            dict(
                gain=float(d.mean()),
                interval=np.quantile(d[idx].mean(axis=1), [0.025, 0.975]).tolist(),
                better=int((d > 0).sum()),
                worse=int((d < 0).sum()),
                unchanged=int((d == 0).sum()),
                iqm=float(np.sort(d)[N // 4 : -N // 4].mean()),
                p=p,
            )
        )
    prev = 0
    for k, r in enumerate(sorted(results, key=lambda r: r["p"])):
        prev = min(1, max(prev, (2 - k) * r["p"]))
        r.update(holm=prev, advance=prev < 0.05 and r["gain"] >= 1 and r["interval"][0] > 0)
    return dict(
        mean=w.mean(axis=0).tolist(),
        silver=(w >= 35).sum(axis=0).tolist(),
        games=sum(r["games"] for r in rows),
        caps=sum(r["caps"] for r in rows),
        changed=sum(r["changed"] for r in rows),
        memory=results[0],
        rotations=results[1],
    )


class Guard:
    """Cancel blocked workers before joining their executor threads."""

    def __init__(self, workers, out, seconds=900):
        self.workers, self.out = workers, out
        self.deadline = time.monotonic() + seconds
        self.done = threading.Event()
        self.reason = None
        self.thread = threading.Thread(target=self.watch, daemon=True)
        self.thread.start()

    def check(self):
        if (self.out / "STOP").exists():
            self.reason = "P41 STOP"
        elif time.monotonic() >= self.deadline:
            self.reason = "P41 deadline"
        if self.reason:
            raise InterruptedError(self.reason)

    def terminate(self):
        for proc in self.workers:
            if proc.poll() is None:
                proc.terminate()
        for proc in self.workers:
            try:
                proc.wait(timeout=2)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait(timeout=2)

    def watch(self):
        while not self.done.wait(0.1):
            try:
                self.check()
            except InterruptedError:
                self.terminate()
                return

    def close(self):
        self.done.set()
        self.thread.join()
        self.terminate()


def run(deps, out):
    out.mkdir()
    root, sim, compiled = verified_inputs(deps)
    source = dict(revision=revision(HERE), sim=SHOWDOWN_COMMIT, compiled=compiled, pret=PRET_COMMIT)
    atomic(out / "manifest.json", source)
    with ExitStack() as stack:
        workers = [
            stack.enter_context(
                subprocess.Popen(
                    ["node", str(WORKER), str(sim), str(root)],
                    stdin=subprocess.PIPE,
                    stdout=subprocess.PIPE,
                    text=True,
                )
            )
            for _ in range(8)
        ]
        pool = stack.enter_context(ThreadPoolExecutor(8))
        guard = Guard(workers, out)
        stack.callback(guard.close)

        def batch(offset):
            tower = Streak(root)
            rows = []
            for i in range(offset, N, 8):
                guard.check()
                if sum(r["games"] for r in rows) + 364 > 75264 // 8:
                    raise RuntimeError("Worker battle budget exhausted")
                rows.append(study(root, workers[offset], tower, i, out))
            guard.check()
            return rows

        rows = sorted(
            itertools.chain.from_iterable(pool.map(batch, range(8))), key=lambda r: r["i"]
        )
        guard.check()
        result = dict(**source, rows=rows, summary=summarize(rows))
        guard.check()
        atomic(out / "results.json", result)
    print(result["summary"])


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--deps", type=Path, required=True)
    cli.add_argument("--out", type=Path, required=True)
    args = cli.parse_args()
    run(args.deps, args.out)
