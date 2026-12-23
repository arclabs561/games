"""Exploratory equal-budget early-generation trio comparison with independent test opponents."""

import argparse
import random
import signal
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from pokemon.frontier_setup import verified_inputs
from pokemon.overnight import HERE, ask, atomic, revision
from pokemon.teams_showdown import seed as battle_seed


def legal(indices, pool):
    species = [pool[i]["species"] for i in indices]
    items = [
        pool[i].get("item", "").lower().replace(" ", "") for i in indices if pool[i].get("item")
    ]
    return len(set(species)) == 3 and len(set(items)) == len(items)


def trio(rng, pool):
    for _ in range(10000):
        indices = rng.sample(range(len(pool)), 3)
        if legal(indices, pool):
            return indices
    raise ValueError("No legal trio within sampling budget")


def experiment(sim, gen, seed, out):
    rng = random.Random(f"P46-{gen}-{seed}")
    with subprocess.Popen(
        ["node", str(HERE / "p46.js"), str(sim)],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        text=True,
    ) as proc:
        pool = ask(proc, dict(pool=True, gen=gen, seed=46000 + seed, phase=1))
        rivals = [trio(rng, pool) for _ in range(16)]
        population = [trio(rng, pool) for _ in range(8)]
        baseline = population[0]
        random_rng = random.Random(f"P46-{gen}-{seed}-random")
        random_candidates = population.copy() + [trio(random_rng, pool) for _ in range(24)]
        history = []

        def evaluate(team, bank, opponents, phase):
            return ask(
                proc,
                dict(
                    games=[
                        dict(
                            gen=gen,
                            team=[pool[i] for i in team],
                            rival=[bank[i] for i in opponent],
                            seed=battle_seed(f"P46-{gen}-{seed}-{phase}-{j}"),
                        )
                        for j, opponent in enumerate(opponents)
                    ]
                ),
            )

        caps = 0
        for _generation in range(4):
            records = [evaluate(t, pool, rivals, "practice") for t in population]
            caps += sum(r["cap"] for game in records for r in game)
            scores = [sum(r["win"] for r in game) for game in records]
            history.append(dict(population=population, scores=scores))
            order = sorted(range(8), key=lambda i: (-scores[i], tuple(population[i])))
            elite = [population[i] for i in order[:2]]
            winner = elite[0]
            children = []
            while len(children) < 6:
                child = rng.choice(elite).copy()
                child[rng.randrange(3)] = rng.randrange(len(pool))
                if legal(child, pool):
                    children.append(child)
            population = elite + children
        random_records = [evaluate(t, pool, rivals, "practice") for t in random_candidates]
        caps += sum(r["cap"] for games in random_records for r in games)
        random_scores = [sum(r["win"] for r in games) for games in random_records]
        random_best = min(range(32), key=lambda i: (-random_scores[i], tuple(random_candidates[i])))
        random_winner = random_candidates[random_best]
        atomic(
            out / f"frozen-{gen}-{seed}.json",
            dict(
                pool=pool,
                winner=winner,
                baseline=baseline,
                history=history,
                random_candidates=random_candidates,
                random_scores=random_scores,
                random_winner=random_winner,
            ),
        )
        with subprocess.Popen(
            ["node", str(HERE / "p46.js"), str(sim)],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            text=True,
        ) as generator:
            test = ask(generator, dict(pool=True, gen=gen, seed=46000 + seed, phase=2))
        opponents = [trio(random.Random(f"P46-{gen}-{seed}-test-{i}"), test) for i in range(64)]
        outcomes = [evaluate(t, test, opponents, "test") for t in [baseline, random_winner, winner]]
        caps += sum(r["cap"] for games in outcomes for r in games)
    result = dict(
        generation=gen,
        seed=seed,
        teams={
            name: [pool[i] for i in indices]
            for name, indices in [
                ("founder", baseline),
                ("random", random_winner),
                ("evolved", winner),
            ]
        },
        pool=pool,
        random_candidates=random_candidates,
        random_scores=random_scores,
        history=history,
        outcomes=outcomes,
        caps=caps,
    )
    atomic(out / f"result-{gen}-{seed}.json", result)
    return result


def summarize(rows):
    results = []
    for gen in range(1, 5):
        group = [r for r in rows if r["generation"] == gen]
        if sorted(r["seed"] for r in group) != list(range(5)):
            raise ValueError("Missing search seeds")
        counts = [[sum(o["win"] for o in arm) for arm in r["outcomes"]] for r in group]
        delta = (np.array(counts)[:, 2] - np.array(counts)[:, 1]) / 64
        draws = np.random.default_rng(46).choice(delta, (10000, 5)).mean(axis=1)
        results.append(
            dict(
                generation=gen,
                counts=counts,
                gain=float(delta.mean()),
                interval=np.quantile(draws, [0.025, 0.975]).tolist(),
                spread=[float(delta.min()), float(delta.max())],
            )
        )
    return results


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--deps", type=Path, required=True)
    cli.add_argument("--out", type=Path, required=True)
    args = cli.parse_args()
    signal.alarm(900)
    args.out.mkdir()
    _, sim, compiled = verified_inputs(args.deps)
    source = dict(revision=revision(HERE), compiled=compiled)
    atomic(args.out / "manifest.json", source)
    with ThreadPoolExecutor(6) as executor:
        futures = [
            executor.submit(experiment, sim, gen, seed, args.out)
            for gen in range(1, 5)
            for seed in range(5)
        ]
        rows = [f.result(timeout=900) for f in futures]
    atomic(
        args.out / "results.json", dict(**source, rows=rows, summary=summarize(rows), games=24320)
    )
