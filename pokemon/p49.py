"""P49. Does adapting to a moving opponent transfer to frozen champions?"""

import argparse
import hashlib
import json
import random
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from pathlib import Path

from pokemon.frontier_setup import verified_inputs
from pokemon.overnight import HERE, ask, atomic, revision
from pokemon.p41 import Guard
from pokemon.p46 import legal, trio
from pokemon.teams_showdown import seed as battle_seed

POLICIES = ("GG", "TG", "GT", "TT")
SEEDS = 64
WORKERS = 14
POINTS = {"W": 2, "L": 0, "D": 1, "C": 1}


def rng(gen, i, stream):
    return random.Random(f"P49-{gen}-{i}-{stream}")


def initial(pool, r):
    teams = []
    while len(teams) < 6:
        team = trio(r, pool)
        if team not in teams:
            teams.append(team)
    return teams


def breed(teams, order, pool, r, anchor=False):
    parents = [teams[k] for k in order[:2]]
    new = [teams[0], teams[next(k for k in order if k != 0)]] if anchor else parents.copy()
    for _ in range(10000):
        child = r.choice(parents).copy()
        child[r.randrange(3)] = r.randrange(len(pool))
        if child not in new and legal(child, pool):
            new.append(child)
            if len(new) == 6:
                return new
    raise ValueError("Insufficient legal mutations")


def rank(teams, points):
    return sorted(range(6), key=lambda k: (-points[k], teams[k]))


def lineup(pool, team):
    return [pool[j] for j in team]


def train(proc, gen, i, check):
    pools = [
        ask(proc, dict(pool=True, gen=gen, seed=49000 + gen * 100 + i, phase=p)) for p in [1, 2]
    ]
    a, b = pools
    founders = [initial(pool, rng(gen, i, f"pool-{j}")) for j, pool in enumerate(pools)]
    record = dict(generation=gen, seed=i, founder=lineup(a, founders[0][0]))
    history = []
    for moving in (False, True):
        teams, rivals = founders
        mutations = rng(gen, i, "challengers")
        opposition = rng(gen, i, "opposition")
        rounds = []
        for epoch in range(5):
            check()
            games = [
                dict(
                    gen=gen,
                    team=lineup(a, t),
                    rival=lineup(b, u),
                    seed=battle_seed(f"P49-train-{gen}-{i}-{epoch}-{j}"),
                )
                for t in teams
                for j, u in enumerate(rivals)
            ]
            results = ask(proc, dict(games=games))
            if len(results) != 36 or any(len(pair) != 2 for pair in results):
                raise ValueError("Incomplete training")
            points = [sum(POINTS[x] for x in pair) for pair in results]
            left = rank(teams, [sum(points[k : k + 6]) for k in range(0, 36, 6)])
            right = rank(rivals, [24 - sum(points[k::6]) for k in range(6)])
            rounds.append(dict(teams=teams, rivals=rivals, results=results, left=left, right=right))
            if epoch < 4:
                teams = breed(teams, left, a, mutations)
                if moving:
                    rivals = breed(rivals, right, b, opposition, True)
        history.append(rounds)
        record["team" if moving else "static"] = lineup(a, teams[left[0]])
        if moving:
            record["opponent"] = lineup(b, rivals[right[0]])
    if history[0][0] != history[1][0]:
        raise ValueError("Unmatched founders")
    return dict(record=record, pools=pools, history=history)


def evaluate(proc, frozen, champions):
    row = frozen["record"]
    gen, i = row["generation"], row["seed"]
    jobs = [
        dict(
            gen=gen,
            team=t,
            rival=row[arm],
            policy=policy,
            seed=battle_seed(f"P49-test-{gen}-{i}-{k}"),
        )
        for arm in ("founder", "static", "team")
        for policy in POLICIES
        for k, t in enumerate(champions[gen - 1])
    ]
    pairs = ask(proc, dict(games=jobs))
    if len(pairs) != 60 or any(len(p) != 2 or not set(p) <= POINTS.keys() for p in pairs):
        raise ValueError("Incomplete tests")
    results = [[pairs[j : j + 5] for j in range(start, start + 20, 5)] for start in (0, 20, 40)]
    return dict(row, results=results)


def fingerprint():
    return {
        key: hashlib.sha256((HERE / key).read_bytes()).hexdigest()
        for key in (
            "p49.py",
            "p49.js",
            "p49_policy.js",
            "p46.js",
            "p46.py",
            "generation_policy.js",
            "results/p46.json",
            "../experiments/plans/P49.md",
        )
    }


def run(deps, out):
    out.mkdir()
    started = time.monotonic()
    _, sim, compiled = verified_inputs(deps)
    source = dict(revision=revision(HERE), compiled=compiled, files=fingerprint(), workers=WORKERS)
    atomic(out / "manifest.json", source)
    panel = json.loads((HERE / "results/p46.json").read_bytes())["rows"]
    champions = [
        [
            r["teams"]["evolved"]
            for r in sorted(panel, key=lambda r: r["seed"])
            if r["generation"] == g
        ]
        for g in range(1, 5)
    ]
    if any(len(x) != 5 for x in champions):
        raise ValueError("Missing champions")
    keys = [(g, i) for i in range(SEEDS) for g in range(1, 5)]
    try:
        with ExitStack() as stack:
            workers = [
                stack.enter_context(
                    subprocess.Popen(
                        ["node", str(HERE / "p49.js"), str(sim)],
                        stdin=subprocess.PIPE,
                        stdout=subprocess.PIPE,
                        text=True,
                    )
                )
                for _ in range(WORKERS)
            ]
            pool = stack.enter_context(ThreadPoolExecutor(WORKERS))
            guard = Guard(workers, out, 1800)
            stack.callback(guard.close)
            for phase in ("train", "test"):
                atomic(out / "status.json", dict(phase=phase))

                def batch(j, phase=phase):
                    try:
                        for gen, i in keys[j::WORKERS]:
                            guard.check()
                            path = out / f"train-{gen}-{i}.json"
                            if phase == "train":
                                atomic(path, train(workers[j], gen, i, guard.check))
                            else:
                                atomic(
                                    out / f"test-{gen}-{i}.json",
                                    evaluate(workers[j], json.loads(path.read_bytes()), champions),
                                )
                    except Exception:
                        guard.reason = "P49 worker failure"
                        raise

                list(pool.map(batch, range(WORKERS)))
                guard.check()
                if fingerprint() != source["files"]:
                    raise ValueError("Source drift")
        rows = [json.loads((out / f"test-{gen}-{i}.json").read_bytes()) for gen, i in sorted(keys)]
        atomic(out / "raw.json", dict(**source, champions=champions, rows=rows))
        atomic(out / "status.json", dict(phase="complete", seconds=time.monotonic() - started))
    except BaseException as e:
        atomic(out / "status.json", dict(phase="failed", reason=str(e)))
        raise


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--deps", type=Path, required=True)
    cli.add_argument("--out", type=Path, required=True)
    args = cli.parse_args()
    run(args.deps, args.out)
