"""Side-balanced crossplay and descriptive strict-majority cycles."""

import argparse
import itertools
import json
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from pokemon.frontier_setup import verified_inputs
from pokemon.overnight import HERE, atomic, revision
from pokemon.teams_showdown import seed as battle_seed


def point(result):
    return 0.5 if result["cap"] or not result["winner"] else float(result["winner"] == "p1")


def summarize(teams, pairs, field):
    matrices = [[[0.5] * 15 for _ in range(15)] for _ in range(3)]
    for p in pairs:
        values = [
            (point(a) + 1 - point(b)) / 2 for a, b in zip(p["first"], p["second"], strict=True)
        ]
        if len(values) != 16:
            raise ValueError("Missing paired repetitions")
        for matrix, subset in zip(matrices, [values, values[:8], values[8:]], strict=True):
            a, b = p["a"], p["b"]
            matrix[a][b] = sum(subset) / len(subset)
            matrix[b][a] = 1 - matrix[a][b]

    def cycles(m):
        result = []
        for a, b, c in itertools.combinations(range(15), 3):
            for triple in [(a, b, c), (a, c, b)]:
                x, y, z = triple
                if m[x][y] > 0.5 and m[y][z] > 0.5 and m[z][x] > 0.5:
                    result.append(list(triple))
        return result

    observed = cycles(matrices[0])
    left = cycles(matrices[1])
    right = cycles(matrices[2])
    ancestors = []
    for k, r in enumerate(field):
        gain = sum(o["win"] for o in r["outcomes"][2]) - sum(o["win"] for o in r["outcomes"][0])
        direct = matrices[0][3 * k + 2][3 * k]
        ancestors.append(
            dict(
                seed=k,
                field_gain=gain / 64,
                direct_points=direct,
                reversal=gain > 0 and direct < 0.5,
            )
        )
    return dict(
        matrix=matrices[0],
        cycles=observed,
        replicated_cycles=[v for v in observed if v in left and v in right],
        ancestors=ancestors,
        duplicate_pairs=[
            [a, b]
            for a, b in itertools.combinations(range(15), 2)
            if teams[a]["team"] == teams[b]["team"]
        ],
        caps=sum(v["cap"] for p in pairs for v in p["first"] + p["second"]),
        ties=sum(not v["winner"] and not v["cap"] for p in pairs for v in p["first"] + p["second"]),
    )


def run(deps, out):
    deadline = time.monotonic() + 600
    out.mkdir()
    _, sim, compiled = verified_inputs(deps)
    source = dict(revision=revision(HERE), compiled=compiled)
    atomic(out / "manifest.json", source)
    prior = json.loads((HERE / "results/p46.json").read_bytes())["rows"]
    generations = []
    for gen in range(1, 5):
        field = sorted((r for r in prior if r["generation"] == gen), key=lambda r: r["seed"])
        teams = [
            dict(kind=kind, seed=r["seed"], team=r["teams"][kind])
            for r in field
            for kind in ["founder", "random", "evolved"]
        ]

        def play(pair, gen=gen, teams=teams):
            if (out / "STOP").exists() or time.monotonic() >= deadline:
                raise TimeoutError("Stopped")
            a, b = pair
            jobs = []
            for k in range(16):
                for x, y in [(a, b), (b, a)]:
                    jobs.append(
                        dict(
                            gen=gen,
                            reportWinner=True,
                            team=teams[x]["team"],
                            rival=teams[y]["team"],
                            seed=battle_seed(f"P48-{gen}-{a}-{b}-{k}"),
                        )
                    )
            raw = subprocess.check_output(
                ["node", str(HERE / "p46.js"), str(sim)],
                input=json.dumps(dict(games=jobs)) + "\n",
                text=True,
                timeout=max(0.1, deadline - time.monotonic()),
            )
            results = json.loads(raw)
            if len(results) != 32:
                raise ValueError("Incomplete pair")
            row = dict(a=a, b=b, first=results[::2], second=results[1::2])
            atomic(out / f"pair-{gen}-{a}-{b}.json", row)
            return row

        with ThreadPoolExecutor(6) as pool:
            pairs = list(pool.map(play, itertools.combinations(range(15), 2)))
        generations.append(
            dict(generation=gen, teams=teams, pairs=pairs, **summarize(teams, pairs, field))
        )
    result = dict(**source, generations=generations, games=13440)
    atomic(out / "results.json", result)
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--deps", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    run(args.deps, args.out)
