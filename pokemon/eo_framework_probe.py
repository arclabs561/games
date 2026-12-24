# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = ["deap==1.4.3", "pygad==3.5.0", "numpy==2.2.6"]
# ///
"""Run isolated framework behavior checks on synthetic cases or recorded Tower contests."""

import argparse
import copy
import importlib.metadata
import itertools
import json
import random
import statistics
from importlib import import_module
from pathlib import Path
from unittest.mock import patch

# These optional dependencies belong to the locked script environment.
np = import_module("numpy")
pygad = import_module("pygad")
base = import_module("deap.base")
tools = import_module("deap.tools")

FIXTURE = ((10, 0, 4, 5), (0, 10, 4, 5), (6, 6, 4, 5))


class Fitness(base.Fitness):
    weights = (1.0,) * 4


class Individual(list):
    def __init__(self, index, fixture=FIXTURE):
        super().__init__([index])
        self.fitness = Fitness(fixture[index])


def survivors(order, fixture=FIXTURE):
    remaining = list(range(3))
    for case in order:
        scores = [fixture[i][case] for i in remaining]
        median = statistics.median(scores)
        epsilon = statistics.median(abs(s - median) for s in scores)
        threshold = max(scores) - epsilon
        remaining = [i for i in remaining if fixture[i][case] >= threshold]
        if len(remaining) == 1:
            break
    return remaining


def deap_probe():
    population = [Individual(i) for i in range(3)]
    for order in itertools.permutations(range(4)):
        expected = survivors(order)
        with (
            patch(
                "random.shuffle",
                side_effect=lambda cases, order=order: cases.__setitem__(slice(None), order),
            ),
            patch("random.choice", side_effect=lambda candidates: candidates[0]),
        ):
            actual = tools.selAutomaticEpsilonLexicase(population, 1)[0]
        assert actual[0] == expected[0]
    with patch("random.choice", return_value=population[0]) as choice:
        selected = tools.selTournament(population, 2, tournsize=3)
        assert choice.call_count == 6
    assert selected[0] is selected[1] is population[0]
    clones = [copy.deepcopy(p) for p in selected]
    clones[0][0] = 99
    assert clones[1][0] == population[0][0] == 0
    return dict(
        lexicase_orders_verified=24,
        fixture=FIXTURE,
        survivors_by_order={
            "".join(map(str, p)): survivors(p) for p in itertools.permutations(range(4))
        },
        tournament_draws_with_replacement=True,
        selection_returns_references=True,
        independent_clones=True,
    )


def pygad_probe(safe):
    calls = []
    snapshots = []

    def fitness(ga, solution, index):
        calls.append([ga.generations_completed, int(solution[0])])
        return float(solution[0] + 100 * ga.generations_completed)

    def generation(ga):
        expected = ga.population[:, 0] + 100 * ga.generations_completed
        snapshots.append(
            dict(
                generation=ga.generations_completed,
                observed=ga.last_generation_fitness.tolist(),
                expected=expected.tolist(),
                stale=int(np.sum(ga.last_generation_fitness != expected)),
            )
        )

    ga = pygad.GA(
        num_generations=2,
        num_parents_mating=2,
        initial_population=[[0], [1], [2], [3]],
        fitness_func=fitness,
        keep_elitism=0 if safe else 1,
        keep_parents=0,
        save_solutions=False,
        save_best_solutions=False,
        crossover_type=None,
        mutation_type=None,
        on_generation=generation,
        random_seed=79,
        suppress_warnings=True,
    )
    ga.run()
    assert (
        all(s["stale"] == 0 for s in snapshots) if safe else any(s["stale"] > 0 for s in snapshots)
    )
    return dict(fitness_calls=calls, generations=snapshots)


def recorded_probe(path):
    rows = json.loads(path.read_bytes())["rows"]
    verified = ties = recorded = 0
    for group in rows:
        for row in group:
            for g, pop in enumerate(row["rounds"][1:]):
                scores = row["rounds"][g]["scores"]
                for i in pop["ids"][2:]:
                    b = row["candidates"][i]
                    for j, (draw, order) in enumerate(zip(b["draws"], b["orders"], strict=True)):
                        fixture = [scores[str(k)] for k in draw]
                        candidates = [Individual(k, fixture) for k in range(3)]
                        remaining = survivors(order, fixture)
                        expected = min(draw[k] for k in remaining)

                        def tie(pool, draw=draw, remaining=remaining):
                            if sorted(c[0] for c in pool) != sorted(remaining):
                                raise ValueError("Different DEAP survivors")
                            return min(pool, key=lambda c: draw[c[0]])

                        with (
                            patch(
                                "random.shuffle",
                                side_effect=lambda x, order=order: x.__setitem__(
                                    slice(None), order
                                ),
                            ),
                            patch("random.choice", side_effect=tie) as pick,
                        ):
                            winner = tools.selAutomaticEpsilonLexicase(candidates, 1)[0]
                        if draw[winner[0]] != expected or pick.call_count != 1:
                            raise ValueError("DEAP filter mismatch")
                        if row["arm"] == "cases":
                            if expected != b["parents"][j]:
                                raise ValueError("Recorded winner differs")
                            recorded += 1
                        verified += 1
                        ties += int(len(remaining) > 1)
    if verified != 3360 or recorded != 1680:
        raise ValueError("Incomplete contest records")
    return dict(verified=verified, recorded=recorded, ties=ties)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--archive", type=Path)
    args = parser.parse_args()
    random.seed(79)
    print(
        json.dumps(
            dict(
                versions={p: importlib.metadata.version(p) for p in ("deap", "pygad", "numpy")},
                deap=deap_probe(),
                contests=recorded_probe(args.archive) if args.archive else None,
                pygad_default_elitism=pygad_probe(False),
                pygad_recomputed=pygad_probe(True),
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
