"""Paired fixed-battle search and independent Tower retests."""

import argparse
import gzip
import random
import signal
import subprocess
import time
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import ExitStack
from pathlib import Path
from queue import Queue
from threading import Lock

import numpy as np

from pokemon.emerald_probe import WORKER, identity
from pokemon.overnight import HERE, ask, atomic, dump, revision
from pokemon.p18 import spread
from pokemon.p18_builds import Builds
from pokemon.p20 import ladder, streak
from pokemon.p20_tower import Tower
from pokemon.p24 import starting_teams
from pokemon.p31_gp import kernels, pool, propose
from pokemon.scale_audit import verify

ARMS = ("gp", "local", "random")
SEEDS = range(1, 21)


class SharedPaths:
    """One cache per fixed pool, schedule seed and player. Never share scores of unseen teams."""

    def __init__(self):
        self.pending = {}
        self.lock = Lock()

    def resolve(self, key, simulate):
        with self.lock:
            owner = key not in self.pending
            if owner:
                self.pending[key] = Future()
            task = self.pending[key]
        if owner:
            try:
                task.set_result(simulate())
            except BaseException as exc:
                task.set_exception(exc)
                raise
        return task.result()


def search(seed, arm, teams, panels, tower, proc, out, *, cache=None, mutator=None):
    discovery, total = (2400, 3600) if mutator else (5000, 6500)
    prefix = "P32" if mutator else "P31"
    panels = list(panels)
    start = time.monotonic()
    rng = random.Random(f"P31-search-{seed}")
    initial = list(range(4)) if mutator else [4 * i for i in rng.sample(range(128), 16)]
    ids = initial.copy()
    seen = []
    scores = []
    batches = []
    caps = 0
    spent = 0
    graphs = kernels(teams) if arm == "gp" else []
    overhead = time.monotonic() - start
    name = f"{seed}-{arm}"
    with gzip.open(out / (name + ".jsonl.gz"), "xt", compresslevel=1) as log:

        def play(i, j, limit):
            nonlocal caps, spent
            if (out / "STOP").exists():
                raise RuntimeError("STOP")
            if j == len(panels):
                extra = ladder(tower, j, prefix=f"{prefix}-search-panel-{seed}")
                atomic(out / f"extra-{name}-{j}.json", extra)
                panels.append(extra)
            panel = panels[j][: limit - spent]

            def simulate():
                return ask(proc, dict(team=teams[i], ladder=panel))

            played = (
                cache.resolve((i, j), simulate)
                if cache is not None and len(panel) == 70
                else simulate()
            )
            verify(0 < len(played) <= len(panel), "bad length")
            spent += len(played)
            caps += int(played[-1]["capped"])
            print(dump([i, j, played]), file=log)
            if len(played) < 70 and played[-1]["winner"] == "p1" and not played[-1]["capped"]:
                verify(spent == limit, "unexpected truncated streak")
                return None
            return streak(played)

        while spent < discovery:
            verify(bool(ids), "pool exhausted")
            for i in ids:
                if spent >= discovery:
                    break
                a = play(i, 0, discovery)
                if spent == discovery:
                    break
                b = play(i, 1, discovery)
                if a is not None and b is not None:
                    seen.append(i)
                    scores.append((a + b) / 2)
            if spent < discovery:
                tick = time.monotonic()
                ids, info = (
                    mutator(teams, seen, scores)
                    if mutator
                    else propose(arm, rng, graphs, seen, scores, len(teams))
                )
                overhead += time.monotonic() - tick
                batches.append(dict(spent=spent, ids=ids, **info))
        best = sorted(range(len(seen)), key=lambda k: -scores[k])[:4]
        shortlist = [seen[k] for k in best]
        rounds = []
        while spent < total:
            row = []
            for i in shortlist:
                if spent == total:
                    break
                w = play(i, len(rounds) + 2, total)
                if w is not None:
                    row.append(w)
            if len(row) == 4:
                rounds.append(row)
        winner = shortlist[int(np.argmax(np.sum(rounds, axis=0)))]
    verify(
        spent == total
        and len(seen) == len(set(seen))
        and len(rounds) >= (total - discovery) // 280,
        "search accounting",
    )
    result = dict(
        seed=seed,
        arm=arm,
        initial=initial,
        seen=seen,
        scores=scores,
        batches=batches,
        shortlist=shortlist,
        rounds=rounds,
        winner=winner,
        team=teams[winner],
        families=len({tuple(sorted(m["species"] for m in teams[i])) for i in seen})
        if mutator
        else len({i // 4 for i in seen}),
        battles=spent,
        caps=caps,
        seconds=time.monotonic() - start,
        acquisition=overhead,
    )
    atomic(out / (name + ".json"), result)
    print(name, len(seen), len(rounds), round(time.monotonic() - start, 1), flush=True)
    return result


def summarize(rows):
    x = np.array([r["lengths"] for r in rows[:-1]]).reshape(20, 3, 64)
    delta = x[:, 0] - x[:, 1]
    result = spread(delta)
    result["iqm"] = float(np.sort(delta.mean(axis=1))[5:15].mean())
    return result


def run(root, sim, out):
    t = time.monotonic()
    out.mkdir()
    tower = Tower(root, 100)
    meta = dict(
        revision=revision(HERE),
        source=revision(root),
        compiled=identity(sim)["compiled"],
        workers=15,
        cost=0,
    )
    atomic(out / "manifest.json", meta)
    with ExitStack() as stack:
        procs = Queue()
        for _ in range(15):
            proc = stack.enter_context(
                subprocess.Popen(
                    ["node", str(WORKER), str(sim.resolve())],
                    stdin=subprocess.PIPE,
                    stdout=subprocess.PIPE,
                    text=True,
                )
            )
            procs.put(proc)
        executor = stack.enter_context(ThreadPoolExecutor(15))
        workers = list(procs.queue)

        def stop():
            for p in workers:
                if p.poll() is None:
                    p.terminate()

        stack.callback(stop)

        def job(fn, *args, **kwargs):
            proc = procs.get()
            try:
                return fn(*args, proc, out, **kwargs)
            finally:
                procs.put(proc)

        futures = []
        families = set()
        species = set()
        setup = 0.0
        with Builds(sim, 100) as box:
            for seed in SEEDS:
                begin = time.monotonic()
                teams = pool(box, seed)
                verify(all(box.valid(teams)), "eligibility")
                families.update(tuple(sorted(m["species"] for m in team)) for team in teams)
                species.update(m["species"] for team in teams for m in team)
                panels = [ladder(tower, j, prefix=f"P31-search-panel-{seed}") for j in range(42)]
                atomic(out / f"pool-{seed}.json", teams)
                with gzip.open(out / f"panels-{seed}.gz", "xt", compresslevel=1) as f:
                    print(dump(panels), file=f)
                setup += time.monotonic() - begin
                cache = SharedPaths()
                for arm in ARMS:
                    futures.append(
                        executor.submit(job, search, seed, arm, teams, panels, tower, cache=cache)
                    )
        rows = [f.result() for f in futures]
        rows.append(
            dict(team=starting_teams()[0][::-1], arm="incumbent", seed=0, battles=0, caps=0)
        )
        atomic(out / "frozen.json", rows)
        print("frozen", time.monotonic() - t, flush=True)
        panel = [ladder(tower, j, prefix="P31-test") for j in range(64)]
        with gzip.open(out / "test.gz", "xt", compresslevel=1) as f:
            print(dump(panel), file=f)

        def test(i, proc, out):
            row = rows[i]
            lengths = []
            games = caps = 0
            with gzip.open(out / f"test-{i}.gz", "xt", compresslevel=1) as f:
                for p in panel:
                    if (out / "STOP").exists():
                        raise RuntimeError("STOP")
                    played = ask(proc, dict(team=row["team"], ladder=p))
                    lengths.append(streak(played))
                    games += len(played)
                    caps += int(played[-1]["capped"])
                    print(dump(played), file=f)
            return dict(row, lengths=lengths, testGames=games, testCaps=caps)

        rows = [f.result() for f in [executor.submit(job, test, i) for i in range(len(rows))]]
    games = sum(r["battles"] + r["testGames"] for r in rows)
    verify(games <= 663280, "budget")
    atomic(
        out / "results.json",
        dict(
            meta,
            rows=rows,
            primary=summarize(rows),
            games=games,
            setup=setup,
            seconds=time.monotonic() - t,
            families=len(families),
            species=len(species),
        ),
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "sim", "out"):
        cli.add_argument("--" + name, type=Path, required=True)
    args = cli.parse_args()

    def deadline(*_):
        raise TimeoutError("P31 deadline")

    signal.signal(signal.SIGALRM, deadline)
    signal.alarm(2400)
    run(args.root, args.sim, args.out)
