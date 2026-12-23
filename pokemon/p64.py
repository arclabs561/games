"""Frozen player transfer on paired first-loss Emerald Tower schedules."""

import argparse
import hashlib
import json
import signal
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from pathlib import Path

import numpy as np

from pokemon.emerald_probe import schedule
from pokemon.emerald_streak import Streak
from pokemon.frontier_setup import verified_inputs
from pokemon.overnight import HERE, ask, atomic, revision
from pokemon.p62 import summarize

MODES = ("original", "v2", "guided", "random", "neural")


def contrast(teams):
    delta = np.array(
        [
            np.array(t["modes"]["guided"]["lengths"]) - np.array(t["modes"]["random"]["lengths"])
            for t in teams
        ]
    )
    per = np.array([delta[:, i::8].mean() for i in range(8)])
    boot = np.random.default_rng(64).choice(per, (10000, 8)).mean(axis=1)
    return dict(
        difference=float(per.mean()),
        interval=np.quantile(boot, [0.025, 0.975]).tolist(),
        by_policy=per.tolist(),
    )


def run(deps, policies, out):
    started = time.monotonic()
    root, sim, engine = verified_inputs(deps)
    frozen = json.loads(policies.read_bytes())
    winners = [r["winners"] for r in frozen["rows"]]
    if len(winners) != 8 or any(len(r[k]) != 10 for r in winners for k in ("guided", "random")):
        raise ValueError("Expected eight frozen ten-gene policy pairs")
    roster = [r["team"] for r in json.loads((HERE / "results/p62.json").read_bytes())["teams"]]
    model = json.loads((HERE / "results/p58-player.json").read_bytes())
    tower = Streak(root)
    panels = [schedule(tower, f"P64-schedule-{i}", 70, True) for i in range(200)]
    results = {}
    with ExitStack() as stack:
        workers = [
            stack.enter_context(
                subprocess.Popen(
                    ["node", str(HERE / "emerald_worker.js"), str(sim), str(root)],
                    stdin=subprocess.PIPE,
                    stdout=subprocess.PIPE,
                    text=True,
                )
            )
            for _ in range(8)
        ]
        assert ask(workers[0], dict(check=roster)) == 4
        pool = stack.enter_context(ThreadPoolExecutor(8))

        def stop():
            for p in workers:
                if p.poll() is None:
                    p.terminate()

        stack.callback(stop)

        def lane(lane):
            p = workers[lane]
            rows = []
            for j, team in enumerate(roster):
                for mode in MODES:
                    for i in range(lane, 200, 8):
                        q = dict(team=team, streak=panels[i])
                        if mode != "original":
                            q["p64"] = dict(mode=mode)
                            if mode in ("guided", "random"):
                                q["p64"]["genes"] = winners[i % 8][mode]
                            if mode == "neural":
                                q["p64"]["model"] = model
                        rows.append((j, mode, i, ask(p, q)))
            return rows

        for rows in pool.map(lane, range(8)):
            for j, m, i, path in rows:
                results[j, m, i] = path
    teams = [
        dict(
            name=" / ".join(m["species"] for m in t),
            team=t,
            modes={m: summarize(t, [results[j, m, i] for i in range(200)]) for m in MODES},
        )
        for j, t in enumerate(roster)
    ]
    games = sum(r["games"] for t in teams for r in t["modes"].values())
    assert games <= 280000
    atomic(
        out,
        dict(
            study="P64",
            teams=teams,
            primary=contrast(teams),
            games=games,
            seconds=time.monotonic() - started,
            revision=revision(HERE),
            engine=engine,
            policies=winners,
            policy_sha256=hashlib.sha256(policies.read_bytes()).hexdigest(),
            model_sha256=hashlib.sha256(
                (HERE / "results/p58-player.json").read_bytes()
            ).hexdigest(),
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for k in ("deps", "policies", "out"):
        parser.add_argument("--" + k, type=Path, required=True)
    args = parser.parse_args()

    def timeout(*_):
        raise TimeoutError("P64 exceeded 420 seconds")

    signal.signal(signal.SIGALRM, timeout)
    signal.alarm(420)
    run(args.deps, args.policies, args.out)
