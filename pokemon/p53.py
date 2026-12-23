"""P53. Factorial trial of feedback-guided donor and slot selection."""

import argparse
import hashlib
import json
import random
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from pathlib import Path

import numpy as np

from pokemon.frontier_setup import verified_inputs
from pokemon.overnight import HERE, ask, atomic, revision
from pokemon.p41 import Guard
from pokemon.p46 import legal, trio
from pokemon.p49 import POINTS, initial, lineup, rank
from pokemon.teams_showdown import seed

ARMS = ("uniform", "donor", "credit", "combined")


def methods(study):
    if study == 53:
        return ARMS
    if study == 54:
        return ("uniform", "uniform_rotate", "combined", "combined_rotate")
    raise ValueError(study)


def stream(*parts, study=53):
    return random.Random("-".join(map(str, (f"P{study}", *parts))))


def weights(history):
    """Only a child observed in two completed epochs can get survival credit."""
    reward = np.zeros(3)
    count = np.full(3, 2)
    for previous, current in zip(history[:-1], history[1:], strict=True):
        for edit in previous["edits"]:
            slot = edit["slot"]
            parent = previous["totals"][edit["parent"]]
            index = edit["child"]
            first = previous["totals"][index] - parent
            later = 0
            if index in previous["order"][:2]:
                child = previous["teams"][index]
                new = current["teams"][:2].index(child)
                later = current["totals"][new] - parent
            reward[slot] += (first + later) / 48
            count[slot] += 1
    mass = np.exp(reward / count / 0.10)
    return (0.25 / 3 + 0.75 * mass / mass.sum()).tolist()


def proposals(history, pool, i, epoch, arm, study=53):
    arm = arm.removesuffix("_rotate")
    last = history[-1]
    teams = last["teams"]
    best = last["order"][:2]
    new = [teams[j] for j in best]
    chances = weights(history) if arm in ("credit", "combined") else [1 / 3] * 3
    edits = []
    for k in range(4):
        parent = k // 2
        idx = best[parent]
        team = teams[idx]
        results = last["matrix"][idx]
        r = stream("edit", i, epoch, k, study=study)
        target = r.choice([j for j, s in enumerate(results) if s == min(results)])
        directed = r.random() < 0.5 and arm in ("donor", "combined")
        donors = {
            m
            for j, t in enumerate(teams)
            if last["matrix"][j][target] > results[target]
            for m in t
            if m not in team
        }
        for _ in range(200):
            slot = r.choices(range(3), weights=chances)[0]
            valid = []
            for m in range(len(pool)):
                child = team.copy()
                child[slot] = m
                if child not in new and legal(child, pool):
                    valid.append(m)
            if not valid:
                continue
            useful = [m for m in valid if m in donors] if directed else []
            child = team.copy()
            child[slot] = r.choice(useful or valid)
            edits.append(
                dict(
                    slot=slot,
                    child=len(new),
                    parent=parent,
                    target=target,
                    directed=directed,
                    used=bool(useful),
                )
            )
            new.append(child)
            break
        else:
            raise ValueError("No valid edit")
    return new, edits, chances


def play(proc, teams, rivals, labels, policy="GG"):
    jobs = [
        dict(gen=3, team=t, rival=u, seed=seed(labels[j]), policy=policy)
        for t in teams
        for j, u in enumerate(rivals)
    ]
    outcomes = ask(proc, dict(games=jobs))
    if len(outcomes) != len(jobs) or any(
        len(pair) != 2 or not set(pair) <= POINTS.keys() for pair in outcomes
    ):
        raise ValueError("Incomplete games")
    return ["".join(p) for p in outcomes]


def generate(proc, i, phase, study=53):
    return ask(proc, dict(pool=True, gen=3, seed=study * 1000 + i, phase=phase))


def practice(bank, i, study):
    panels = [initial(bank, stream("practice", i, study=study))]
    if study == 54:
        panels.extend(initial(bank, stream("practice", i, e, study=study)) for e in range(1, 8))
    return panels


def train(proc, i, guard, study=53):
    pool, bank = generate(proc, i, 1, study), generate(proc, i, 2, study)
    panels = practice(bank, i, study)
    start = initial(pool, stream("initial", i, study=study))
    arms = {}
    for arm in methods(study):
        history = []
        teams, edits, chances = start, [], [1 / 3] * 3
        for epoch in range(8):
            guard.check()
            panel = panels[epoch if arm.endswith("_rotate") else 0]
            rivals = [lineup(bank, t) for t in panel]
            games = play(
                proc,
                [lineup(pool, t) for t in teams],
                rivals,
                [f"P{study}-train-{i}-{epoch}-{k}" for k in range(6)],
            )
            scores = [sum(POINTS[v] for v in pair) for pair in games]
            matrix = [scores[j : j + 6] for j in range(0, 36, 6)]
            totals = list(map(sum, matrix))
            order = rank(teams, totals)
            history.append(
                dict(
                    teams=teams,
                    edits=edits,
                    chances=chances,
                    games=games,
                    matrix=matrix,
                    totals=totals,
                    order=order,
                )
            )
            if epoch < 7:
                teams, edits, chances = proposals(history, pool, i, epoch, arm, study)
        arms[arm] = history
    if any(h[0] != arms["uniform"][0] for h in arms.values()):
        raise ValueError("Founder mismatch")
    if study == 54:
        return dict(i=i, pool=pool, bank=bank, panels=panels, arms=arms)
    return dict(i=i, pool=pool, rivals=rivals, arms=arms)


def evaluate(proc, record, study=53):
    i = record["i"]
    bank = generate(proc, i, 3, study)
    rivals = [lineup(bank, trio(stream("fresh", i, j, study=study), bank)) for j in range(64)]
    finalists = []
    for arm in methods(study):
        last = record["arms"][arm][-1]
        finalists.append(lineup(record["pool"], last["teams"][last["order"][0]]))
    games = play(proc, finalists, rivals, [f"P{study}-test-{i}-{k}" for k in range(64)])
    return dict(i=i, teams=finalists, outcomes=[games[j : j + 64] for j in range(0, 256, 64)])


def run(deps, out, study=53):
    start = time.monotonic()
    out.mkdir()
    _, sim, compiled = verified_inputs(deps)
    files = {
        name: hashlib.sha256((HERE / name).read_bytes()).hexdigest()
        for name in ["p53.py", "p49.js", "p49.py", "p46.js", "generation_policy.js"]
    }
    source = dict(
        study=study,
        revision=revision(HERE),
        compiled=compiled,
        files=files,
    )
    atomic(out / "manifest.json", source)
    try:
        with ExitStack() as stack:
            procs = [
                stack.enter_context(
                    subprocess.Popen(
                        ["node", str(HERE / "p49.js"), str(sim)],
                        stdin=subprocess.PIPE,
                        stdout=subprocess.PIPE,
                        text=True,
                    )
                )
                for _ in range(14)
            ]
            executor = stack.enter_context(ThreadPoolExecutor(14))
            guard = Guard(procs, out, 1800)
            stack.callback(guard.close)
            for phase in ("train", "test"):
                atomic(out / "status.json", dict(phase=phase))

                def batch(k, phase=phase):
                    try:
                        for i in range(k, 64, 14):
                            guard.check()
                            path = out / f"train-{i}.json"
                            if phase == "train":
                                atomic(path, train(procs[k], i, guard, study))
                            else:
                                atomic(
                                    out / f"test-{i}.json",
                                    evaluate(procs[k], json.loads(path.read_bytes()), study),
                                )
                    except Exception:
                        guard.reason = f"P{study} failed"
                        raise

                list(executor.map(batch, range(14)))
                guard.check()
        for name, digest in files.items():
            if hashlib.sha256((HERE / name).read_bytes()).hexdigest() != digest:
                raise ValueError(f"Source changed during run: {name}")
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
