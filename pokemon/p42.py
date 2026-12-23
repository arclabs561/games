"""P42 exploratory evolution of guarded support-move rules."""

import argparse
import json
import random
import subprocess
import time
from pathlib import Path

import numpy as np

from pokemon.emerald_probe import WORKER, schedule
from pokemon.emerald_streak import Streak
from pokemon.frontier_setup import verify_engine
from pokemon.overnight import HERE, atomic, revision
from pokemon.submission import emerald

WHEN = "always opening healthy hurt unboosted unstatused finish".split()
ACTION = "setup reflect toxic recovery damage knockout".split()


def mutate(program, rng):
    child = [list(rule) for rule in program]
    rule = [rng.choice(WHEN), rng.choice(ACTION)]
    op = rng.randrange(3)
    if not child or op == 0 and len(child) < 3:
        child.insert(rng.randrange(len(child) + 1), rule)
    elif op == 1:
        child[rng.randrange(len(child))] = rule
    else:
        child.pop(rng.randrange(len(child)))
    return child


def summarize(rows):
    delta = np.array([(r["evolved"]["wins"] - r["baseline"]["wins"]) / 64 for r in rows])
    samples = np.random.default_rng(42).choice(delta, (10000, len(delta))).mean(axis=1)
    return dict(
        difference=float(delta.mean()), interval=np.quantile(samples, [0.025, 0.975]).tolist()
    )


def run(deps, out):
    out.mkdir()
    start = time.monotonic()
    sim, root = deps / "showdown/dist/sim", deps / "pokeemerald"
    receipt = dict(revision=revision(HERE), compiled=verify_engine(sim))
    recipe = json.loads((HERE / "submissions/emerald.json").read_text())["team"]
    recipe[2]["moves"] = ["PSYCHIC", "CALM_MIND", "TOXIC", "REFLECT"]
    prepared = emerald(root, recipe)
    team = [prepared["team"][i] for i in [2, 0, 1]]
    atomic(out / "manifest.json", dict(**receipt, preparation=prepared, team=team))
    tower, count, frozen = Streak(root), 0, []

    def worker(request):
        nonlocal count
        count += len(request.get("games", []))
        if count > 2320 or time.monotonic() - start > 600 or (out / "STOP").exists():
            raise RuntimeError("Experiment budget or stop")
        raw = subprocess.check_output(
            ["node", str(WORKER), str(sim), str(root)],
            input=json.dumps(request) + "\n",
            text=True,
            timeout=max(1, 600 - (time.monotonic() - start)),
        )
        return json.loads(raw)

    worker(dict(check=[team]))
    for seed in range(5):
        rng = random.Random(seed)
        panel = schedule(tower, f"P42-practice-{seed}", 14)
        population = [[]] + [mutate([], rng) for _ in range(7)]
        generations = []
        for _generation in range(3):
            scores = []
            for program in population:
                games = worker(
                    dict(games=[dict(g, team=team, program=program, frontier=True) for g in panel])
                )
                wins = sum(g["winner"] == "p1" and not g["capped"] for g in games)
                scores.append(wins)
            ranked = sorted(
                range(8), key=lambda i: (-scores[i], len(population[i]), json.dumps(population[i]))
            )
            generations.append(dict(programs=population, scores=scores))
            elite = [population[i] for i in ranked[:2]]
            population = elite + [mutate(rng.choice(elite), rng) for _ in range(6)]
        frozen.append(dict(seed=seed, program=elite[0], generations=generations))
    atomic(out / "frozen.json", frozen)
    rows = []
    support = {"Calm Mind", "Toxic", "Reflect", "Thunder Wave"}
    for entry in frozen:
        panel = schedule(tower, f"P42-test-{entry['seed']}", 64)
        row = dict(seed=entry["seed"], program=entry["program"])
        for name, program in [("baseline", []), ("evolved", entry["program"])]:
            games = worker(
                dict(
                    games=[
                        dict(g, team=team, program=program, frontier=True, trace=True)
                        for g in panel
                    ]
                )
            )
            atomic(out / f"seed-{entry['seed']}-{name}.json", games)
            moves = [
                line.split("|")[3]
                for game in games
                for line in game["log"]
                if line.startswith("|move|p1")
            ]
            row[name] = dict(
                wins=sum(g["winner"] == "p1" and not g["capped"] for g in games),
                caps=sum(g["capped"] for g in games),
                moves=len(moves),
                support={m: moves.count(m) for m in sorted(support)},
            )
        rows.append(row)
    result = dict(
        **receipt,
        rows=rows,
        **summarize(rows),
        games=count,
        seconds=time.monotonic() - start,
        team=team,
    )
    atomic(out / "results.json", result)
    return result


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--deps", type=Path, required=True)
    cli.add_argument("--out", type=Path, required=True)
    args = cli.parse_args()
    print(json.dumps(run(args.deps.resolve(), args.out)))
