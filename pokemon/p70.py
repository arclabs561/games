"""Paired Tower player-estimate correction on P69's unchanged first founders."""

import argparse
import hashlib
import itertools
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
from pokemon.p41 import Guard
from pokemon.p53_report import read

FILES = (
    "p70.py",
    "emerald_worker.js",
    "emerald_player.js",
    "emerald_script.js",
    "emerald_streak.py",
    "policy_v2.js",
    "results/p69.json",
)


def hashes():
    return {k: hashlib.sha256((HERE / k).read_bytes()).hexdigest() for k in FILES}


def summarize(rows):
    if len(rows) != 210 or [r["i"] for r in rows] != list(range(210)):
        raise ValueError("Expected210 ordered founders")
    for row in rows:
        for name in ("old", "corrected"):
            r = row[name]
            lengths = r["lengths"]
            if (
                not isinstance(lengths, list)
                or len(lengths) != 8
                or any(type(x) is not int or not 0 <= x <= 70 for x in lengths)
            ):
                raise ValueError("Invalid streak lengths")
            if r["games"] != sum(min(70, x + 1) for x in lengths):
                raise ValueError("Battle accounting")
            if type(r["caps"]) is not int or not 0 <= r["caps"] <= 8:
                raise ValueError("Cap count")
    old = np.array([r["old"]["lengths"] for r in rows])
    new = np.array([r["corrected"]["lengths"] for r in rows])
    difference = new - old
    units = difference.sum(axis=0)
    d = units / 210
    draws = np.random.default_rng(70).integers(8, size=(10000, 8))
    interval = np.quantile(d[draws].mean(axis=1), [0.025, 0.975]).tolist()
    signs = np.array(list(itertools.product([-1, 1], repeat=8)))
    p = float(np.mean(abs(signs @ units) >= abs(units.sum())))
    mean = float(d.mean())
    team = difference.sum(axis=1)
    return dict(
        means=dict(old=float(old.mean()), corrected=float(new.mean())),
        difference=mean,
        interval=interval,
        p=p,
        middle=float(np.sort(d)[2:6].mean()),
        by_schedule=d.tolist(),
        better=int((difference > 0).sum()),
        tied=int((difference == 0).sum()),
        worse=int((difference < 0).sum()),
        by_team=dict(
            better=int((team > 0).sum()), tied=int((team == 0).sum()), worse=int((team < 0).sum())
        ),
        silver={a: int((v >= 35).sum()) for a, v in [("old", old), ("corrected", new)]},
        gold={a: int((v >= 70).sum()) for a, v in [("old", old), ("corrected", new)]},
        caps={a: sum(r[a]["caps"] for r in rows) for a in ("old", "corrected")},
        games=sum(r[a]["games"] for r in rows for a in ("old", "corrected")),
        advance=bool(mean >= 0.5 and interval[0] > 0 and p < 0.05),
    )


def run(deps, out):
    out.mkdir()
    start = time.monotonic()
    root, sim, compiled = verified_inputs(deps)
    source = dict(revision=revision(HERE), compiled=compiled, files=hashes())
    inputs = read(HERE / "results/p69.json")["rows"]
    if len(inputs) != 210 or [r["i"] for r in inputs] != list(range(210)):
        raise ValueError("P69 founders")
    teams = [r["builds"][0]["team"] for r in inputs]
    tower = Streak(root)
    panels = [schedule(tower, f"P70-test-{i}", 70, True) for i in range(8)]
    atomic(out / "manifest.json", source)
    atomic(out / "panels.json", panels)
    try:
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
                for _ in range(4)
            ]
            executor = stack.enter_context(ThreadPoolExecutor(4))
            guard = Guard(workers, out, max(1, 600 - (time.monotonic() - start)))
            stack.callback(guard.close)
            for p in workers:
                if ask(p, dict(schedules=panels)) != 8:
                    raise ValueError("Schedule count")
            atomic(out / "status.json", dict(phase="running"))

            def lane(k):
                result = []
                for i in range(k, 210, 4):
                    guard.check()
                    row = dict(i=i, team=teams[i])
                    for a in ("old", "corrected"):
                        q: dict = dict(evaluateTeams=[teams[i]])
                        if a == "corrected":
                            q["buildAware"] = True
                        values = ask(workers[k], q)
                        if len(values) != 1:
                            raise ValueError("Missing team evaluation")
                        row[a] = values[0]
                    atomic(out / f"team-{i}.json", row)
                    result.append(row)
                return result

            rows = sorted(
                itertools.chain.from_iterable(executor.map(lane, range(4))), key=lambda r: r["i"]
            )
            guard.check()
        if hashes() != source["files"]:
            raise ValueError("Source drift")
        result = dict(
            **source, rows=rows, summary=summarize(rows), seconds=time.monotonic() - start
        )
        atomic(out / "p70.json", result)
        atomic(out / "status.json", dict(phase="complete"))
        return result
    except BaseException as e:
        atomic(out / "status.json", dict(phase="failed", reason=str(e)))
        raise


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--deps", type=Path, required=True)
    cli.add_argument("--out", type=Path, required=True)
    a = cli.parse_args()
    print(run(a.deps, a.out)["summary"])
