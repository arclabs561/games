"""One masked neural player for four generations of singles."""

import argparse
import itertools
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
from pokemon.p46 import trio
from pokemon.p49 import lineup
from pokemon.p55 import digest
from pokemon.scale_audit import verify
from pokemon.teams_showdown import seed
from pokemon.universal_net import REWARD, Player

FILES = [
    "p58.py",
    "universal_net.py",
    "universal_worker.js",
    "universal_obs.js",
    "p46.js",
    "generation_policy.js",
    "generation_policy_v2.js",
]
MODES = ("random", "initial", "half", "final", "baseline")


def build(proc, i, g, phase, n):
    pool = ask(proc, dict(pool=True, gen=g, phase=phase, seed=58200 + i))
    rng = random.Random(f"P58c-{i}-{g}-{phase}")
    seen = set()
    result = []
    while len(result) < n:
        team = lineup(pool, trio(rng, pool))
        key = tuple(m["species"] for m in team)
        if phase >= 3 and key in seen:
            continue
        seen.add(key)
        result.append(team)
    return result


def pairs(proc, i, g, test):
    n = 256 if test else 512
    phase = 3 if test else 1
    return [
        dict(
            gen=g,
            team=t,
            rival=u,
            seed=seed(f"P58c-{test}-{i}-{g}-{k}"),
            reverse=rev,
            randomSeed=int(seed(f"P58c-action-{test}-{i}-{g}-{k}-{rev}")[-8:], 16),
        )
        for k, (t, u) in enumerate(
            zip(build(proc, i, g, phase, n), build(proc, i, g, phase + 1, n), strict=True)
        )
        for rev in [False, True]
    ]


def score(s):
    verify(len(s) == 512 and set(s) <= REWARD.keys(), "Outcomes")
    return sum(REWARD[x] for x in s) / len(s)


def summarize(rows):
    verify([r["i"] for r in rows] == list(range(5)), "Training seeds")
    means = []
    for g in range(4):
        modes = (*MODES, "revised") if g == 2 else MODES
        means.append({m: float(np.mean([score(r["games"][g][m]) for r in rows])) for m in modes})
    diffs = np.array(
        [np.mean([score(g["final"]) - score(g["baseline"]) for g in r["games"]]) for r in rows]
    )
    boot = np.random.default_rng(58).integers(5, size=(10000, 5))
    flips = np.array(list(itertools.product([-1, 1], repeat=5)))
    return dict(
        means=means,
        diffs=diffs.tolist(),
        difference=float(diffs.mean()),
        middle=float(np.sort(diffs)[1:-1].mean()),
        interval=np.quantile(diffs[boot].mean(axis=1), [0.025, 0.975]).tolist(),
        p=float(np.mean(abs(flips @ diffs) >= abs(diffs.sum()))),
    )


def trial(i, procs, executor, guard, out, generator):
    def dispatch(jobs):
        guard.check()

        def job(k):
            answer = ask(procs[k], jobs[k])
            verify(len(answer) == len(jobs[k]["games"]), "Batch size")
            return answer

        return list(executor.map(job, range(len(jobs))))

    def banks(test):
        banks = [pairs(generator, i, g, test) for g in range(1, 5)]
        atomic(out / f"panels-{i}-{int(test)}.json", banks)
        return banks

    train = banks(False)
    dim = ask(procs[0], dict(probe=train[0][0]))["inputs"]
    player = Player(dim, 58200 + i)
    weights = {"initial": player.weights()}
    outcomes = []
    frozen = weights["initial"]
    for step in range(64):
        if step % 8 == 0:
            frozen = player.weights()
        jobs = []
        current = player.weights()
        for bank in train:
            for side in range(2):
                j = 16 * step + 8 * side
                jobs.append(
                    dict(
                        games=[dict(q, mode="sample") for q in bank[j : j + 8]],
                        model=current,
                        opponentModel=frozen if side else None,
                    )
                )
        episodes = list(itertools.chain.from_iterable(dispatch(jobs)))
        player.update(episodes)
        outcomes.append("".join(e["outcome"] for e in episodes))
        if step + 1 in (32, 64):
            weights["half" if step == 31 else "final"] = player.weights()
        if (step + 1) % 8 == 0:
            atomic(out / f"model-{i}-{step + 1}.json", player.weights())
            atomic(out / "status.json", dict(phase="train", i=i, step=step + 1))
    atomic(out / "status.json", dict(phase="test", i=i))
    games = []
    teams = []
    for g, bank in enumerate(banks(True), 1):
        teams.append([[[m["species"] for m in q[k]] for k in ("team", "rival")] for q in bank[::2]])
        results = {}
        for mode in (*MODES, "revised") if g == 3 else MODES:
            jobs = [
                dict(
                    model=weights.get(mode),
                    games=[
                        dict(q, mode="greedy" if mode in weights else mode)
                        for q in bank[j : j + 64]
                    ],
                )
                for j in range(0, 512, 64)
            ]
            results[mode] = "".join(e["outcome"] for batch in dispatch(jobs) for e in batch)
        games.append(results)
    return dict(i=i, training=outcomes, teams=teams, games=games, inputs=dim)


def run(deps, out):
    out.mkdir()
    start = time.monotonic()
    try:
        _, sim, compiled = verified_inputs(deps)
        files = {k: digest(HERE / k) for k in FILES}
        manifest = dict(revision=revision(HERE), compiled=compiled, files=files)
        atomic(out / "manifest.json", manifest)
        rows = []
        with ExitStack() as stack:
            procs = [
                stack.enter_context(
                    subprocess.Popen(
                        ["node", str(HERE / "universal_worker.js"), str(sim)],
                        stdin=subprocess.PIPE,
                        stdout=subprocess.PIPE,
                        text=True,
                    )
                )
                for _ in range(9)
            ]
            executor = stack.enter_context(ThreadPoolExecutor(8))
            guard = Guard(procs, out, 1800)
            stack.callback(guard.close)
            for i in range(5):
                row = trial(i, procs[:8], executor, guard, out, procs[8])
                atomic(out / f"trial-{i}.json", row)
                rows.append(row)
                guard.check()
        verify(files == {k: digest(HERE / k) for k in FILES}, "Source drift")
        atomic(
            out / "p58.json",
            dict(
                **manifest,
                rows=rows,
                summary=summarize(rows),
                model=digest(out / "model-0-64.json"),
                panels={p.name: digest(p) for p in sorted(out.glob("panels-*.json"))},
            ),
        )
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
