"""Player and team-order sensitivity of a fixed observed counter cycle."""

import argparse
import itertools
import json
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from pokemon.frontier_setup import verified_inputs
from pokemon.overnight import HERE, atomic, revision
from pokemon.teams_showdown import seed

EDGES = [(2, 11), (11, 12), (12, 2)]
BASE = (0, 1, 2)
ORDERS = (
    [(BASE, BASE)]
    + [(p, BASE) for p in itertools.permutations(BASE) if p != BASE]
    + [(BASE, p) for p in itertools.permutations(BASE) if p != BASE]
)
POLICIES = ("GG", "TG", "GT", "TT")


def summarize(rows):
    if len(rows) != 132:
        raise ValueError("Expected all 132 configurations")
    result = []
    for edge in EDGES:
        policies = []
        for policy in POLICIES:
            group = [r for r in rows if tuple(r["edge"]) == edge and r["policy"] == policy]
            if [tuple(map(tuple, r["orders"])) for r in group] != ORDERS:
                raise ValueError("Incomplete orders")
            scores = []
            for r in group:
                if len(r["outcomes"]) != 32 or any(
                    len(p) != 2 or not set(p) <= {"W", "L", "D", "C"} for p in r["outcomes"]
                ):
                    raise ValueError("Incomplete repetitions")
                scores.append(
                    sum({"W": 1, "L": 0, "D": 0.5, "C": 0.5}[x] for p in r["outcomes"] for x in p)
                    / 64
                )
            policies.append(
                dict(
                    policy=policy,
                    baseline=scores[0],
                    minimum=min(scores),
                    maximum=max(scores),
                    scores=scores,
                    reversals=[r["orders"] for r, s in zip(group, scores, strict=True) if s < 0.5],
                )
            )
        result.append(dict(edge=edge, policies=policies))
    return result


def run(deps, out):
    out.mkdir()
    _, sim, compiled = verified_inputs(deps)
    source = dict(revision=revision(HERE), compiled=compiled)
    atomic(out / "manifest.json", source)
    old = json.loads((HERE / "results/p48.json").read_bytes())["generations"][2]
    for a, b in EDGES:
        if old["matrix"][a][b] != 1:
            raise ValueError("Wrong cycle")
    teams = old["teams"]
    deadline = time.monotonic() + 600
    keys = list(itertools.product(EDGES, POLICIES, ORDERS))

    def play(key):
        edge, policy, orders = key
        if (out / "STOP").exists() or time.monotonic() >= deadline:
            raise TimeoutError("STOP or deadline")
        jobs = [
            dict(
                gen=3,
                team=[teams[edge[0]]["team"][i] for i in orders[0]],
                rival=[teams[edge[1]]["team"][i] for i in orders[1]],
                policy=policy,
                seed=seed(f"P52-{edge[0]}-{edge[1]}-{k}"),
            )
            for k in range(32)
        ]
        raw = subprocess.check_output(
            ["node", str(HERE / "p49.js"), str(sim)],
            input=json.dumps(dict(games=jobs)) + "\n",
            text=True,
            timeout=max(0.1, deadline - time.monotonic()),
        )
        row = dict(edge=edge, policy=policy, orders=orders, outcomes=json.loads(raw))
        atomic(out / f"{keys.index(key)}.json", row)
        return row

    with ThreadPoolExecutor(4) as pool:
        rows = list(pool.map(play, keys))
    result = dict(
        **source,
        rows=rows,
        summary=summarize(rows),
        games=8448,
        caps=sum(x == "C" for r in rows for p in r["outcomes"] for x in p),
    )
    atomic(out / "results.json", result)
    return result


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--deps", type=Path, required=True)
    cli.add_argument("--out", type=Path, required=True)
    args = cli.parse_args()
    run(args.deps, args.out)
