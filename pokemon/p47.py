"""Compare fixed opponent panels with first-loss survivor denominators."""

import argparse
import json
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from pokemon.emerald_probe import WORKER, schedule
from pokemon.emerald_streak import Streak
from pokemon.frontier_setup import verified_inputs
from pokemon.overnight import HERE, atomic, revision
from pokemon.submission import emerald


def summarize(rows):
    if [r["i"] for r in rows] != list(range(64)):
        raise ValueError("Expected all 64 attempts")
    w = np.array([r["wins"] for r in rows])
    if w.shape != (64, 70) or not np.isin(w, [0, 1]).all():
        raise ValueError("Expected 70 binary outcomes")
    alive = np.concatenate([np.ones((64, 1), dtype=int), np.cumprod(w, axis=1)], axis=1)
    idx = np.random.default_rng(47).integers(64, size=(10000, 64))
    rounds = []
    for k in range(10):
        a, b = 7 * k, 7 * k + 7
        brain = [j for j in range(a, b) if j in (34, 69)]
        ordinary = [j for j in range(a, b) if j not in brain]
        means = w[:, a:b].mean(axis=1)
        rounds.append(
            dict(
                round=k + 1,
                battles=[a + 1, b],
                fixed_wins=int(w[:, a:b].sum()),
                fixed_games=448,
                interval=np.quantile(means[idx].mean(axis=1), [0.025, 0.975]).tolist(),
                reached=int(alive[:, a].sum()),
                survived=int(alive[:, b].sum()),
                conditional_wins=int((alive[:, a:b] * w[:, a:b]).sum()),
                conditional_games=int(alive[:, a:b].sum()),
                ordinary_wins=int(w[:, ordinary].sum()),
                ordinary_games=len(ordinary) * 64,
                brain_wins=int(w[:, brain].sum()),
                brain_games=len(brain) * 64,
            )
        )
    return dict(rounds=rounds, games=int(w.size), caps=sum(r["caps"] for r in rows))


def run(deps, out):
    out.mkdir()
    root, sim, compiled = verified_inputs(deps)
    source = dict(revision=revision(HERE), compiled=compiled)
    atomic(out / "manifest.json", source)
    deadline = time.monotonic() + 600

    def one(i):
        recipe = json.loads((HERE / "submissions/emerald.json").read_bytes())["team"]
        for slot, m in enumerate(recipe):
            m["seed"] = 470000 + 3 * i + slot
        prepared = emerald(root, recipe)
        panel = schedule(Streak(root), f"P47-test-{i}", 70, True)
        jobs = [dict(g, team=prepared["team"], frontier=True) for g in panel]
        if (out / "STOP").exists() or time.monotonic() >= deadline:
            raise TimeoutError("STOP or deadline")
        with subprocess.Popen(
            ["node", str(WORKER), str(sim), str(root)],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        ) as proc:
            payload = json.dumps(dict(games=jobs)) + "\n"
            while True:
                try:
                    stdout, stderr = proc.communicate(payload, timeout=0.25)
                    if proc.returncode:
                        raise RuntimeError(stderr)
                    break
                except subprocess.TimeoutExpired:
                    payload = None
                    if (out / "STOP").exists() or time.monotonic() >= deadline:
                        proc.kill()
                        proc.communicate()
                        raise TimeoutError("STOP or deadline") from None
        results = json.loads(stdout)
        if len(results) != 70:
            raise ValueError("Missing battles")
        atomic(out / f"paths-{i}.json", dict(prepared=prepared, panel=panel, results=results))
        return dict(
            i=i,
            team=prepared["team"],
            wins=[int(b["winner"] == "p1" and not b["capped"]) for b in results],
            caps=sum(b["capped"] for b in results),
        )

    with ThreadPoolExecutor(6) as workers:
        rows = list(workers.map(one, range(64)))
    result = dict(**source, rows=rows, summary=summarize(rows))
    atomic(out / "results.json", result)
    return result


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--deps", type=Path, required=True)
    cli.add_argument("--out", type=Path, required=True)
    args = cli.parse_args()
    print(json.dumps(run(args.deps, args.out)["summary"]))
