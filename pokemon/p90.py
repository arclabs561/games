"""Test trios chosen by member scores against the P75 finalists on new lists."""

import argparse
import itertools
import random
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from queue import Queue

import numpy as np

from pokemon.emerald_probe import schedule
from pokemon.emerald_streak import Streak
from pokemon.frontier_setup import verified_inputs
from pokemon.overnight import HERE, ask, atomic, revision
from pokemon.p53_report import read
from pokemon.p55 import digest
from pokemon.scale_audit import verify

WORKERS = 10
PENALTY = 10.0
SIZE = 24
FILES = (
    "p90.py",
    "emerald_worker.js",
    "emerald_player.js",
    "emerald_script.js",
    "results/p75.json",
)


def design(rows, index):
    """Indicators for the three members, then for the lead."""
    n = len(index)
    x = np.zeros((len(rows), 2 * n))
    for r, names in enumerate(rows):
        x[r, [index[s] for s in names]] = 1
        x[r, n + index[names[0]]] = 1
    return x


def ridge(x, y):
    return np.linalg.solve(x.T @ x + PENALTY * np.eye(x.shape[1]), x.T @ y)


def centered(scores, groups):
    means = np.array([scores[groups == g].mean() for g in range(groups.max() + 1)])
    return scores - means[groups]


def ranked(weights, species):
    """Every unordered trio with its best lead, highest prediction first."""
    n = len(species)
    member, lead = weights[:n], weights[n:]
    rows = []
    for trio in itertools.combinations(range(n), 3):
        first = max(trio, key=lambda i: (lead[i], -i))
        rows.append((member[list(trio)].sum() + lead[first], first, trio))
    rows.sort(key=lambda r: (-r[0], r[2]))
    return [([species[f], *(species[i] for i in t if i != f)], float(v)) for v, f, t in rows]


def choose(source):
    """Freeze the four sets using the P75 screen alone."""
    species = sorted(source["presets"])
    index = {s: i for i, s in enumerate(species)}
    screen = source["screen"]
    scores = np.array([s["score"] for s in screen], float)
    groups = np.arange(len(screen)) // 4000
    z = centered(scores, groups)
    x = design([s["names"] for s in screen], index)

    def team(names):
        pairs = zip(names, source["items"], strict=True)
        return [dict(source["presets"][n], item=item) for n, item in pairs]

    order = ranked(ridge(x, z), species)
    predicted = {tuple(sorted(n)): v for n, v in order}
    model = [dict(team=team(n), predicted=v) for n, v in order[:SIZE]]
    finalists = [
        dict(team=f["builds"][0]["team"], draw=f["draw"])
        for f in source["finalists"]
        if f["draw"] >= 0
    ]
    rng = random.Random("P90-anchor")
    anchor = []
    for partner in rng.sample([s for s in species if s not in ("Latios", "Metagross")], SIZE):
        names = ["Latios", "Metagross", partner]
        rng.shuffle(names)
        anchor.append(dict(team=team(names), predicted=predicted[tuple(sorted(names))]))
    chosen = random.Random("P90-random").sample(range(len(screen)), 120)
    held = {}
    for g in range(5):
        w = ridge(x[groups != g], z[groups != g])
        held.update({i: float(x[i] @ w) for i in chosen if groups[i] == g})
    rand = [
        dict(team=team(screen[i]["names"]), draw=i, predicted=held[i], own=float(z[i]))
        for i in chosen
    ]
    return dict(model=model, finalists=finalists, anchor=anchor, random=rand)


def pool(script, sim, root, stack, count=WORKERS):
    out = Queue()
    for _ in range(count):
        proc = subprocess.Popen(
            ["node", str(HERE / script), str(sim), str(root)],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            text=True,
        )
        stack.append(proc)
        out.put(proc)
    return out


def close(stack):
    for proc in stack:
        proc.kill()
        proc.wait()


def spread(available, jobs, deadline, label):
    """Run one request per job on whichever worker is free, keeping job order."""

    def one(job):
        verify(time.monotonic() < deadline, "Deadline")
        proc = available.get()
        try:
            return ask(proc, job)
        finally:
            available.put(proc)

    rows = []
    with ThreadPoolExecutor(WORKERS) as executor:
        for row in executor.map(one, jobs):
            rows.append(row)
            if len(rows) % 100 == 0:
                print(label, len(rows), "of", len(jobs), flush=True)
    return rows


def run(deps, out):
    out.mkdir()
    start = time.monotonic()
    root, sim, engine = verified_inputs(deps)
    source = read(HERE / "results/p75.json")
    verify(source["compiled"] == engine, "Engine drift")
    files = {f: digest(HERE / f) for f in FILES}
    sets = choose(source)
    verify([len(v) for v in sets.values()] == [24, 24, 24, 120], "Set sizes")
    atomic(out / "frozen.json", sets)
    entries = [e for rows in sets.values() for e in rows]
    stack: list = []
    try:
        available = pool("emerald_worker.js", sim, root, stack)
        panels = [schedule(Streak(root), f"P90-test-{i}", 70, True) for i in range(64)]
        for proc in stack:
            verify(ask(proc, dict(schedules=panels)) == 64, "Panel size")
        jobs = [dict(evaluateTeams=[e["team"]], buildAware=True) for e in entries]
        rows = spread(available, jobs, start + 1200, "teams")
    finally:
        close(stack)
    for e, r in zip(entries, rows, strict=True):
        verify(len(r[0]["lengths"]) == 64, "Lists")
        e["test"] = r[0]["lengths"]
    verify(all(digest(HERE / f) == v for f, v in files.items()), "Code drift")
    atomic(
        out / "raw.json",
        dict(
            revision=revision(HERE),
            compiled=engine,
            files=files,
            games=sum(r[0]["games"] for r in rows),
            caps=sum(r[0]["caps"] for r in rows),
            seconds=round(time.monotonic() - start),
            sets=sets,
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--deps", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    run(args.deps, args.out)
