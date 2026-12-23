"""Evaluate frozen level-50 trios on fresh source-derived Tower schedules."""

import argparse
import signal
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from pathlib import Path

import numpy as np

from pokemon.emerald_builds import options, validate
from pokemon.emerald_eligibility import validate as eligible
from pokemon.emerald_probe import schedule
from pokemon.emerald_streak import Streak
from pokemon.frontier_setup import verified_inputs
from pokemon.overnight import HERE, Box, ask, atomic, revision
from pokemon.p20 import streak

TRIOS = (
    ("Salamence", "Milotic", "Breloom"),
    ("Metagross", "Starmie", "Hariyama"),
    ("Swampert", "Gardevoir", "Skarmory"),
    ("Slaking", "Manectric", "Ludicolo"),
)
SPECIAL = {"Milotic", "Starmie", "Gardevoir", "Manectric", "Ludicolo"}


def interval(k, n):
    z = 1.959963984540054
    center = (k / n + z * z / (2 * n)) / (1 + z * z / n)
    width = z * ((k / n * (1 - k / n) + z * z / (4 * n)) / n) ** 0.5 / (1 + z * z / n)
    return [center - width, center + width]


def teams(root):
    box = Box(root)
    result = []
    for trio in TRIOS:
        team = [
            box.materialize((name, int(name in SPECIAL), item, ""))[0]
            for name, item in zip(trio, ("Lum Berry", "Leftovers", "Sitrus Berry"), strict=True)
        ]
        for mon in team:
            mon.update(happiness=255)
            if mon["species"] in {"Salamence", "Metagross"}:
                build = options(root, mon["species"])[0]
                validate([build])
                mon["moves"] = build["moves"]
        eligible(team)
        result.append(team)
    return result


def summarize(team, paths):
    lengths = [streak(p) for p in paths]
    return dict(
        name=" / ".join(m["species"] for m in team),
        team=team,
        starts=len(paths),
        lengths=lengths,
        mean=float(np.mean(lengths)),
        median=float(np.median(lengths)),
        faced35=sum(n >= 34 for n in lengths),
        faced70=sum(n >= 69 for n in lengths),
        clear35=sum(n >= 35 for n in lengths),
        clear70=sum(n >= 70 for n in lengths),
        clear35_interval=interval(sum(n >= 35 for n in lengths), len(paths)),
        clear70_interval=interval(sum(n >= 70 for n in lengths), len(paths)),
        caps=sum(b["capped"] for p in paths for b in p),
        games=sum(map(len, paths)),
    )


def run(deps, out):
    started = time.monotonic()
    root, sim, engine = verified_inputs(deps)
    roster = teams(root)
    tower = Streak(root)
    panels = [schedule(tower, f"P62-schedule-{i}", 70, True) for i in range(200)]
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
        for p in workers:
            assert ask(p, dict(check=roster)) == 4
        pool = stack.enter_context(ThreadPoolExecutor(4))

        def terminate():
            for p in workers:
                if p.poll() is None:
                    p.terminate()

        stack.callback(terminate)

        def one(pair):
            p, team = pair
            return summarize(team, [ask(p, dict(team=team, streak=panel)) for panel in panels])

        rows = list(pool.map(one, zip(workers, roster, strict=True)))
    result = dict(
        study="P62",
        scope="Level 50 singles, first loss through battle 70",
        revision=revision(HERE),
        engine=engine,
        teams=rows,
        games=sum(r["games"] for r in rows),
        seconds=time.monotonic() - started,
        limitations=[
            "Fixed imperfect catalog specimens and restricted partner movesets",
            "Source trainer script interpreter and heuristic player, not cartridge replay",
            "Independent random words exclude cartridge RNG coupling",
            "No apprentices or record mixing",
            "Manual archetypes, no optimization",
        ],
    )
    atomic(out, result)
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--deps", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()

    def timeout(*_):
        raise TimeoutError("P62 exceeded 240 seconds")

    signal.signal(signal.SIGALRM, timeout)
    signal.alarm(240)
    run(a.deps, a.out)
