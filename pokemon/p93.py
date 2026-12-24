"""Compare rules for whom to copy in real Tower battles."""

import argparse
import json
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from pokemon.copying import search, shortlist
from pokemon.emerald_probe import schedule
from pokemon.emerald_streak import Streak
from pokemon.frontier_setup import verified_inputs
from pokemon.overnight import HERE, ask, atomic, revision
from pokemon.p53_report import read
from pokemon.p55 import digest
from pokemon.p90 import close, pool
from pokemon.scale_audit import verify

RULES = ("content", "success", "prestige", "conformist", "baldwin", "lamarck")
SEEDS = 10
NAMED = 4
TESTS = 32
WORKERS = 6
FILES = ("p93.py", "copying.py", "p91_worker.js", "emerald_player.js", "emerald_script.js")


def streaks(proc, teams, panel):
    """One streak per team on one list."""
    return [
        ask(
            proc,
            dict(
                planned=dict(team=t, streak=panel, mons={}, parties=[None] * 70, stream=0, margin=1)
            ),
        )["length"]
        for t in teams
    ]


def run(deps, out):
    out.mkdir(exist_ok=True)
    start = time.monotonic()
    root, sim, engine = verified_inputs(deps)
    source = read(HERE / "results/p75.json")
    verify(source["compiled"] == engine, "Engine drift")
    files = {f: digest(HERE / f) for f in FILES}
    commit = revision(HERE)
    species = sorted(source["presets"])

    def team(trio):
        return [
            dict(source["presets"][species[i]], item=item)
            for i, item in zip(trio, source["items"], strict=True)
        ]

    tower = Streak(root)
    panels = {
        (s, g): schedule(tower, f"P93-search-{s}-{g}", 70, True)
        for s in range(SEEDS)
        for g in range(15)
    }
    tests = [schedule(tower, f"P93-test-{i}", 70, True) for i in range(TESTS)]
    stack: list = []
    try:
        available = pool("p91_worker.js", sim, root, stack, WORKERS)

        def job(key):
            seed, rule = key
            path = out / f"{rule}-{seed}.json"
            if path.exists():
                saved = json.loads(path.read_bytes())
                verify(saved["files"] == files, "Saved run used other code")
                return saved
            proc = available.get()
            try:

                def attempt(trios, generation):
                    verify(time.monotonic() < start + 3600, "Deadline")
                    return streaks(proc, [team(t) for t in trios], panels[seed, generation])

                h = search(rule, attempt, len(species), np.random.default_rng([93, seed]))
                named = shortlist(h, NAMED)
                results = [streaks(proc, [team(t) for t in named], p) for p in tests]
                row = dict(
                    rule=rule,
                    seed=seed,
                    files=files,
                    trios=h.trios,
                    scores=h.scores,
                    generation=h.generation,
                    named=named,
                    test=np.array(results).T.tolist(),
                )
                atomic(path, row)
                print(rule, seed, round(time.monotonic() - start), flush=True)
                return row
            finally:
                available.put(proc)

        with ThreadPoolExecutor(WORKERS) as executor:
            rows = list(executor.map(job, [(s, r) for s in range(SEEDS) for r in RULES]))
    finally:
        close(stack)
    verify(all(digest(HERE / f) == v for f, v in files.items()), "Code drift")
    for r in rows:
        del r["files"]
    atomic(
        out / "raw.json",
        dict(
            revision=commit,
            compiled=engine,
            files=files,
            species=species,
            seconds=round(time.monotonic() - start),
            rows=rows,
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--deps", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    run(args.deps, args.out)
