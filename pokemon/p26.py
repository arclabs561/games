"""Exploratory four-member doubles search with a fixed directed policy."""

import argparse
import copy
import json
import random
import subprocess
from pathlib import Path

import numpy as np

from pokemon.overnight import HERE, atomic, revision


def run(sim):
    builds = list(json.loads((HERE / "results/p16.json").read_bytes())["builds"].values())

    def ask(message):
        result = subprocess.run(
            ["node", str(HERE / "p26_worker.js"), str(sim.resolve())],
            input=json.dumps(message) + "\n",
            text=True,
            capture_output=True,
            timeout=180,
            check=True,
        )
        return json.loads(result.stdout)

    def draw(rng, parent=None):
        for _ in range(1000):
            team = copy.deepcopy(parent) if parent else copy.deepcopy(rng.sample(builds, 4))
            if parent:
                team[rng.randrange(4)] = copy.deepcopy(rng.choice(builds))
            for mon in team:
                mon["level"] = 100
                for key in list(mon):
                    if key.startswith("_"):
                        del mon[key]
            if ask({"check": [team]})[0]:
                return team
        raise ValueError("No legal team")

    rng = random.Random("P26-train")
    teams = [draw(rng) for _ in range(12)]
    rivals = [draw(rng) for _ in range(24)]
    seeds = [[rng.randrange(65536) for _ in range(4)] for _ in rivals]

    def evaluate(players, opponents, states):
        games = [
            dict(team=t, rival=r, seed=s)
            for t in players
            for r, s in zip(opponents, states, strict=True)
        ]
        raw = ask({"games": games})
        return [raw[i : i + len(opponents)] for i in range(0, len(raw), len(opponents))]

    def wins(row):
        return sum(r["winner"] == "p1" and not r["capped"] for r in row)

    train = evaluate(teams, rivals, seeds)
    parents = sorted(range(12), key=lambda i: -wins(train[i]))[:4]
    children = [draw(rng, teams[rng.choice(parents)]) for _ in range(12)]
    teams += children
    train += evaluate(children, rivals, seeds)
    selected = max(range(24), key=lambda i: wins(train[i]))
    rng = random.Random("P26-test")
    foes = [draw(rng) for _ in range(64)]
    states = [[rng.randrange(65536) for _ in range(4)] for _ in foes]
    test = evaluate([teams[0], teams[selected]], foes, states)
    delta = np.array([int(r["winner"] == "p1" and not r["capped"]) for r in test[1]]) - np.array(
        [int(r["winner"] == "p1" and not r["capped"]) for r in test[0]]
    )
    atomic(
        HERE / "results/p26.json",
        dict(
            format="Gen III doubles pilot",
            level=100,
            policy="directed base-power/type heuristic; automatic forced switches",
            limitations=[
                "Individual battles, no Tower schedule",
                "Showdown default PP Ups",
                "One search seed",
                "Limited attack heuristic",
                "Single mutation generation",
                "Transfer legality; acquisition hours unmodeled",
            ],
            revision=revision(HERE),
            sim=revision(sim),
            teams=teams,
            train=train,
            test=test,
            trainingOpponents=rivals,
            trainingSeeds=seeds,
            testOpponents=foes,
            testSeeds=states,
            selected=selected,
            games=704,
            difference=float(delta.mean()),
            interval=np.quantile(
                np.random.default_rng(0).choice(delta, (10000, 64)).mean(axis=1), [0.025, 0.975]
            ).tolist(),
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sim", type=Path, required=True)
    run(parser.parse_args().sim)
