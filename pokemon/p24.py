"""Search for a challenger using first-loss streaks and a protected incumbent."""

import argparse
import gzip
import json
import random
import signal
import subprocess
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from pathlib import Path

import numpy as np

from pokemon.emerald_probe import WORKER, identity
from pokemon.overnight import HERE, ask, atomic, dump, revision
from pokemon.p18 import spread, strip
from pokemon.p18_builds import Builds
from pokemon.p20 import ladder, streak
from pokemon.p20_tower import Tower
from pokemon.scale_audit import verify


def starting_teams():
    d = json.loads((HERE / "results/p20.json").read_bytes())
    ref = next(r["team"] for r in d["rows"] if r["arm"] == "Latios")
    others = [
        r["team"] for r in d["rows"] if r["arm"] == "structured" and r["policy"] == "original"
    ]
    verify(
        len(others) == 5 and [m["species"] for m in ref] == ["Dragonite", "Tyranitar", "Latios"],
        "reference",
    )
    return ref, others


def key(team):
    return tuple(map(Builds.key, team))


def generate(rng, box, parents, donors):
    population = parents.copy()
    seen = set(map(key, population))
    for _ in range(100):
        batch = []
        for _ in range(16 - len(population)):
            t = rng.choice(parents).copy()
            i = rng.randrange(3)
            op = rng.randrange(6)
            if op == 0:
                j = (i + rng.choice((1, 2))) % 3
                t[i], t[j] = t[j], t[i]
            elif op == 1:
                t[i] = box.draw(rng)
            elif op in (2, 3):
                t[i] = rng.choice(rng.choice(parents if op == 2 else donors))
            else:
                child = box.mutate(t[i], rng)
                if child["_prep"]["mutation"] not in ("moves", "item", "training"):
                    continue
                t[i] = child
            t = strip(t)
            if key(t) not in seen:
                batch.append(t)
                seen.add(key(t))
        if batch:
            population.extend(t for t, ok in zip(batch, box.valid(batch), strict=True) if ok)
        if len(population) == 16:
            return population
    raise ValueError("Could not create 16 legal trios")


def ranking(rng, paths):
    indices = list(range(1, len(paths)))
    rng.shuffle(indices)
    return sorted(
        indices, key=lambda i: (sum(paths[i]), sum(v >= 35 for v in paths[i])), reverse=True
    )


def summarize(lengths, nominee):
    x = np.asarray(lengths)
    verify(x.shape == (6, 128) and x.min() >= 0 and x.max() <= 70, "invalid test")
    pairs = x[1:] - x[0]
    delta = pairs[nominee - 1]
    sample = np.random.default_rng(0).choice(delta, (10000, 128)).mean(axis=1)
    primary = dict(
        difference=float(delta.mean()),
        interval=np.quantile(sample, [0.025, 0.975]).tolist(),
        detectable=float(2.8 * delta.std(ddof=1) / np.sqrt(128)),
        longer=int((delta > 0).sum()),
        shorter=int((delta < 0).sum()),
        same=int((delta == 0).sum()),
    )
    return dict(primary=primary, aggregate=spread(pairs))


def run(root, sim, out):
    out.mkdir()
    tower = Tower(root, 100)
    ref, donors = starting_teams()
    meta = dict(
        revision=revision(HERE),
        source=revision(root),
        sim=revision(sim),
        compiled=identity(sim)["compiled"],
        cost=0,
        workers=10,
    )
    atomic(out / "manifest.json", meta)
    games = caps = 0
    teams = [ref]
    margins = []
    with ExitStack() as stack:
        box = stack.enter_context(Builds(sim, 100))
        verify(all(box.valid([ref, *donors])), "invalid founder")
        procs = [
            stack.enter_context(
                subprocess.Popen(
                    ["node", str(WORKER), str(sim.resolve())],
                    stdin=subprocess.PIPE,
                    stdout=subprocess.PIPE,
                    text=True,
                )
            )
            for _ in range(10)
        ]
        pool = stack.enter_context(ThreadPoolExecutor(10))

        def stop_workers():
            for p in procs:
                if p.poll() is None:
                    p.terminate()

        stack.callback(stop_workers)

        def play(label, players, n):
            nonlocal games, caps
            verify(
                games + len(players) * n * 70 <= 260000 and all(box.valid(players)),
                "budget or eligibility",
            )
            panels = [ladder(tower, i, prefix="P24-" + label) for i in range(n)]
            paths = [[-1] * n for _ in players]

            def work(k):
                results = []
                for index in range(k, len(players) * n, 10):
                    i, j = divmod(index, n)
                    if (out / "STOP").exists():
                        raise RuntimeError("STOP")
                    played = ask(procs[k], dict(ladder=panels[j], team=players[i]))
                    results.append((i, j, streak(played), played))
                return results

            with gzip.open(out / (label + ".jsonl.gz"), "xt", compresslevel=1) as log:
                print(dump(dict(panels=panels, teams=players)), file=log)
                for group in pool.map(work, range(10)):
                    for i, j, w, played in group:
                        verify(paths[i][j] == -1, "repeated attempt")
                        paths[i][j] = w
                        games += len(played)
                        caps += int(played[-1]["capped"])
                        print(dump([i, j, played]), file=log)
            verify(min(map(min, paths)) >= 0, "partial panel")
            atomic(
                out / (label + ".json"), dict(teams=players, lengths=paths, games=games, caps=caps)
            )
            print(label, games, flush=True)
            return paths

        for s in range(1, 6):
            rng = random.Random(f"P24-search-{s}")
            parents = [ref, *donors]
            best = []
            for gen in range(1, 6):
                entrants = generate(rng, box, parents, donors)
                paths = play(f"train-{s}-{gen}", entrants, 6)
                ranked = ranking(rng, paths)
                parents = [ref] + [entrants[i] for i in ranked[:4]]
                best.extend((entrants[i], paths[i]) for i in ranked[:2])
            shortlist = []
            for i in ranking(rng, [[]] + [v for _, v in best]):
                t = best[i - 1][0]
                if key(t) not in set(map(key, shortlist)):
                    shortlist.append(t)
            verify(len(shortlist) >= 4, "too few distinct challengers")
            final = [ref, *shortlist[:4]]
            paths = play(f"shortlist-{s}", final, 24)
            i = ranking(rng, paths)[0]
            teams.append(final[i])
            margins.append(sum(paths[i]) - sum(paths[0]))
        nominee = 1 + margins.index(max(margins))
        atomic(out / "frozen.json", dict(teams=teams, nominee=nominee, margins=margins))
        lengths = play("test", teams, 128)
    atomic(
        out / "results.json",
        dict(
            meta,
            teams=teams,
            lengths=lengths,
            nominee=nominee,
            margins=margins,
            games=games,
            caps=caps,
            **summarize(lengths, nominee),
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("root", "sim", "out"):
        parser.add_argument("--" + arg, type=Path, required=True)
    args = parser.parse_args()

    def deadline(*_):
        raise TimeoutError("P24 deadline")

    signal.signal(signal.SIGALRM, deadline)
    signal.alarm(900)
    run(args.root, args.sim, args.out)
