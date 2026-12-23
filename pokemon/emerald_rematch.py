"""P15-rematch. Replay P14's frozen teams against the approximate and scripted opponents."""

import argparse
import gzip
import hashlib
import json
import subprocess
import time
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

import numpy as np

from pokemon.emerald_probe import LEADS, WORKER, identity, paired, play_streak, schedule
from pokemon.emerald_streak import Streak
from pokemon.overnight import HERE, ask, atomic, dump, revision

OPPONENTS = ("approximate", "script")
SEEDS = range(1, 21)
LIMIT = 1200


def source(sim):
    paths = [
        Path(__file__),
        HERE / "emerald_script.js",
        HERE / "results/p14.json",
        HERE.parent / "experiments/plans/P15-rematch.md",
    ]
    code = identity(sim)
    code["files"].update({p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in paths})
    return code


def frozen():
    return json.loads((HERE / "results/p14.json").read_bytes())["teams"]


def play_seed(root, sim, out, seed, deadline):
    """Both phases for one seed. Every pair of team and opponent shares its encounters."""
    tower = Streak(root)
    teams = frozen()
    counts = {}
    caps = games = 0
    with gzip.open(out / f"seed-{seed:02}.jsonl.gz", "xt") as log:
        for opponent in OPPONENTS:
            command = ["node", str(WORKER), str(sim)] + [str(root)] * (opponent == "script")
            with subprocess.Popen(
                command, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True
            ) as proc:
                for phase in ("late", "streak"):
                    panel = schedule(tower, f"P15-{phase}-{seed}", 70, phase == "streak")

                    def play(team, offset, size, name, opponent=opponent, phase=phase, panel=panel):
                        nonlocal caps, games
                        if time.time() > deadline or (out / "STOP").exists():
                            raise RuntimeError("Deadline or stop")
                        block = panel[offset : offset + size]
                        request = [dict(**p, team=team, trace=False) for p in block]
                        results = ask(proc, dict(games=request))
                        if len(results) != size:
                            raise ValueError("Missing result")
                        games += size
                        caps += sum(b["capped"] for b in results)
                        for i, b in enumerate(results, offset):
                            row = dict(opponent=opponent, phase=phase, team=name, game=i, **b)
                            print(dump(row), file=log)
                        return [int(b["winner"] == "p1" and not b["capped"]) for b in results]

                    for name, team in teams.items():
                        counts[f"{opponent}/{phase}/{name}"] = (
                            sum(play(team, 0, 70, name))
                            if phase == "late"
                            else play_streak(team, panel, partial(play, name=name))
                        )
            if proc.returncode:
                raise RuntimeError("Worker failed")
    return dict(seed=seed, counts=counts, games=games, caps=caps)


def summarize(rows):
    rows = sorted(rows, key=lambda r: r["seed"])
    if [r["seed"] for r in rows] != list(SEEDS):
        raise ValueError("Expected every seed once")
    series = {k: [r["counts"][k] for r in rows] for k in rows[0]["counts"]}
    late = {k: v for k, v in series.items() if "/late/" in k}
    return dict(
        moves={
            o: {n: paired(late[f"{o}/late/{n}"], late[f"{o}/late/{n} revised"]) for n in LEADS}
            for o in OPPONENTS
        },
        opponents={
            n: paired(late[f"approximate/late/{n}"], late[f"script/late/{n}"]) for n in frozen()
        },
        streaks={
            k: dict(
                median=float(np.median(v)),
                silver=sum(x >= 35 for x in v),
                gold=sum(x >= 70 for x in v),
            )
            for k, v in series.items()
            if "/streak/" in k
        },
        series=series,
        games=sum(r["games"] for r in rows),
        caps=sum(r["caps"] for r in rows),
    )


def run(root, sim, out):
    out.mkdir()
    start = time.time()
    code = source(sim)
    atomic(
        out / "manifest.json",
        dict(revision=revision(HERE), pret=revision(root), source=code, start=start),
    )
    n = len(SEEDS)
    with ProcessPoolExecutor(2) as pool:
        rows = list(
            pool.map(play_seed, [root] * n, [sim] * n, [out] * n, SEEDS, [start + LIMIT] * n)
        )
    if source(sim) != code:
        raise RuntimeError("Source drift")
    result = dict(**summarize(rows), seconds=round(time.time() - start, 1), source=code)
    atomic(out / "results.json", result)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("root", "sim", "out"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument(
        "--verify",
        action="store_true",
        help="Compare all seed counts and summaries with the recorded rematch",
    )
    args = parser.parse_args()
    result = run(args.root.resolve(), args.sim.resolve(), args.out)
    if args.verify:
        recorded = json.loads((HERE / "results/p15-rematch.json").read_bytes())
        if result["source"]["compiled"] != recorded["source"]["compiled"]:
            raise ValueError("Compiled Showdown differs")
        for key in ("series", "moves", "opponents", "streaks", "games", "caps"):
            if result[key] != recorded[key]:
                raise ValueError(f"Rematch differs in {key}")
    print(json.dumps({k: result[k] for k in ("moves", "opponents", "streaks", "games", "caps")}))
