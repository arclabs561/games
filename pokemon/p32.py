"""Generate new legal teams on exact mutation rings around good parents."""

import argparse
import gzip
import json
import random
import signal
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from pathlib import Path
from queue import Queue
from threading import Lock

import numpy as np

from pokemon.emerald_probe import WORKER, identity
from pokemon.overnight import HERE, ask, atomic, dump, revision
from pokemon.p18 import spread, strip
from pokemon.p18_builds import Builds
from pokemon.p20 import ladder, streak
from pokemon.p20_tower import Tower
from pokemon.p24 import key
from pokemon.p31 import SEEDS, SharedPaths, search
from pokemon.p31_gp import kernels, posterior
from pokemon.scale_audit import verify

ARMS = ("mixed", "single", "guided")


def edits(parent, child):
    old = {m["species"]: m for m in parent}
    new = {m["species"]: m for m in child}
    kept = old.keys() & new.keys()
    changes = ["species"] * (3 - len(kept))
    if [n for n in old if n in kept] != [n for n in new if n in kept]:
        changes.append("order")
    for n in sorted(kept):
        a, b = old[n], new[n]
        for k in ("item", "ability", "nature"):
            if a[k] != b[k]:
                changes.append(k)
        if key([a])[0][7] != key([b])[0][7]:
            changes.append("training")
        changes += ["move"] * sum(x != y for x, y in zip(a["moves"], b["moves"], strict=True))
    return changes


def mutate(box, rng, parent, radius):
    t = parent.copy()
    original = {m["species"] for m in t}
    for _ in range(radius):
        i = rng.randrange(3)
        if t[i]["species"] not in original:
            return None
        op = rng.randrange(7)
        if op == 0:
            j = rng.choice([1, 2])
            t[0], t[j] = t[j], t[0]
        elif op == 1:
            m = box.draw(rng)
            if m["species"] in original:
                return None
            t[i] = m
        else:
            m = box.mutate(t[i], rng)
            if m["_prep"]["mutation"] == "specimen":
                return None
            t[i] = m
    if len({m["species"] for m in t}) < 3:
        return None
    t = strip(t)
    return t if len(edits(parent, t)) == radius else None


def generation(box, lock, rng, parent, known, radii):
    options = {}
    for radius in set(radii):
        accepted = []
        for _ in range(100):
            trials = []
            for _ in range(60):
                t = mutate(box, rng, parent, radius)
                if t is not None and key(t) not in known:
                    known.add(key(t))
                    trials.append(t)
                    if len(trials) == 12:
                        break
            if trials:
                with lock:
                    valid = box.valid(trials)
                accepted.extend(t for t, ok in zip(trials, valid, strict=True) if ok)
            if len(accepted) >= radii.count(radius):
                break
        verify(len(accepted) >= radii.count(radius), "not enough legal proposals")
        options[radius] = iter(accepted)
    return [next(options[r]) for r in radii]


def compete(seed, arm, founders, panels, tower, box, lock, proc, out):
    teams = founders.copy()
    links = {}

    def suggest(teams, seen, scores):
        rng = random.Random(f"P32-{seed}-{len(seen)}")
        top = sorted(seen, key=lambda i: -scores[i])[:4]
        parent = rng.choice(top)
        radii = [1] * 8 if arm == "single" else [rng.randint(1, 3) for _ in range(8)]
        candidates = generation(box, lock, rng, teams[parent], set(map(key, teams)), radii)
        chosen = list(range(4))
        info = dict(parent=parent, radii=radii)
        if arm == "guided":
            mu, sd, h = posterior(kernels(teams + candidates), seen, scores)
            values = (mu + 1.5 * sd)[-8:]
            chosen = sorted(range(8), key=lambda i: -values[i])[:4]
            info.update(kernel=h, ucb=values.tolist())
        ids = []
        for i in chosen:
            k = len(teams)
            ids.append(k)
            links[k] = dict(parent=parent, changes=edits(teams[parent], candidates[i]))
            teams.append(candidates[i])
        info["choices"] = chosen
        return ids, info

    row = search(seed, arm, teams, panels, tower, proc, out, mutator=suggest)
    atomic(out / f"teams-{seed}-{arm}.json", teams)
    k = row["winner"]
    row.update(
        changes=[dict(v, child=i) for i, v in links.items() if i < len(row["seen"])],
        parent=teams[links[k]["parent"]] if k in links else None,
    )
    return row


def summarize(rows):
    x = np.array([r["lengths"] for r in rows[:60]]).reshape(20, 3, 48)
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

        previous = json.loads((HERE / "results/p31.json").read_bytes())["rows"]
        lock = Lock()
        with Builds(sim, 100) as box:
            for seed in SEEDS:
                teams = []
                for r in [previous[-1], *previous[3 * seed - 3 : 3 * seed], *previous]:
                    if key(r["team"]) not in set(map(key, teams)):
                        teams.append(r["team"])
                    if len(teams) == 4:
                        break
                verify(all(box.valid(teams)), "invalid founder")
                panels = [ladder(tower, j, prefix=f"P32-search-panel-{seed}") for j in range(32)]
                with gzip.open(out / f"panels-{seed}.gz", "xt", compresslevel=1) as f:
                    print(dump(panels), file=f)
                for arm in ARMS:
                    futures.append(
                        executor.submit(job, compete, seed, arm, teams, panels, tower, box, lock)
                    )
            rows = [f.result() for f in futures]
        rows.append(dict(team=previous[-1]["team"], arm="incumbent", seed=0, battles=0, caps=0))
        for row in rows[:60]:
            if row["parent"]:
                row["parentIndex"] = len(rows)
                rows.append(
                    dict(team=row["parent"], arm="parent", seed=row["seed"], battles=0, caps=0)
                )
        atomic(out / "frozen.json", rows)
        print("frozen", time.monotonic() - t, flush=True)
        panel = [ladder(tower, j, prefix="P32-test") for j in range(48)]
        with gzip.open(out / "test.gz", "xt", compresslevel=1) as f:
            print(dump(panel), file=f)

        shared = SharedPaths()

        def test(i, proc, out):
            row = rows[i]
            lengths = []
            games = caps = 0
            with gzip.open(out / f"test-{i}.gz", "xt", compresslevel=1) as f:
                for j, p in enumerate(panel):
                    if (out / "STOP").exists():
                        raise RuntimeError("STOP")
                    played = shared.resolve(
                        (dump(row["team"]), j),
                        lambda p=p: ask(proc, dict(team=row["team"], ladder=p)),
                    )
                    lengths.append(streak(played))
                    games += len(played)
                    caps += int(played[-1]["capped"])
                    print(dump(played), file=f)
            return dict(row, lengths=lengths, testGames=games, testCaps=caps)

        rows = [f.result() for f in [executor.submit(job, test, i) for i in range(len(rows))]]
    games = sum(r["battles"] + r["testGames"] for r in rows)
    verify(games <= 622560, "budget")
    atomic(
        out / "results.json",
        dict(
            meta,
            rows=rows,
            primary=summarize(rows),
            games=games,
            seconds=time.monotonic() - t,
        ),
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "sim", "out"):
        cli.add_argument("--" + name, type=Path, required=True)
    args = cli.parse_args()

    def deadline(*_):
        raise TimeoutError("P32 deadline")

    signal.signal(signal.SIGALRM, deadline)
    signal.alarm(1200)
    run(args.root, args.sim, args.out)
