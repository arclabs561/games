"""Sample legal single move replacements around fixed Tower teams."""

import argparse
import copy
import gzip
import json
import random
import signal
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from pokemon.emerald_probe import WORKER, identity
from pokemon.overnight import HERE, ask, atomic, revision
from pokemon.p18_builds import Builds
from pokemon.p20 import ladder, streak
from pokemon.p20_tower import Tower
from pokemon.p24 import starting_teams
from pokemon.p25 import analyze


def variants(teams, box):
    rows = [
        dict(base=i, slot=None, nature=None, moveSlot=None, move=None, team=t)
        for i, t in enumerate(teams)
    ]
    rng = random.Random("P27-moves")
    for i, team in enumerate(teams):
        for slot, mon in enumerate(team):
            options = sorted(
                {m for template in box.templates[mon["species"]] for m in template["moves"]}
                | {"Thunderbolt", "Ice Beam", "Flamethrower", "Psychic"} - set(mon["moves"])
            )
            options = [m for m in options if m not in mon["moves"]]
            for move_slot in range(4):
                rng.shuffle(options)
                for move in options:
                    child = copy.deepcopy(team)
                    child[slot]["moves"][move_slot] = move
                    if box.valid([child])[0]:
                        rows.append(
                            dict(
                                base=i,
                                slot=slot,
                                nature=None,
                                moveSlot=move_slot,
                                move=move,
                                team=child,
                            )
                        )
                        break
    return rows


def run(root, sim, out):
    out.mkdir()
    ref, donors = starting_teams()
    with Builds(sim, 100) as box:
        rows = variants([ref, *donors], box)
        if not all(box.valid([r["team"] for r in rows])):
            raise ValueError("Illegal entrant")
    panels = [ladder(Tower(root, 100), i, prefix="P25") for i in range(8)]
    meta = dict(
        revision=revision(HERE),
        source=revision(root),
        engine=identity(sim),
        level=100,
        workers=6,
        cost=0,
        starts=8,
        policy="original",
    )
    atomic(out / "manifest.json", dict(meta, rows=rows))
    with gzip.open(out / "panels.json.gz", "wt") as f:
        json.dump(panels, f)

    def work(k):
        count = caps = 0
        with subprocess.Popen(
            ["node", str(WORKER), str(sim.resolve())],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            text=True,
        ) as proc:
            try:
                with gzip.open(out / f"worker-{k}.jsonl.gz", "wt") as log:
                    for i in range(k, len(rows), 6):
                        lengths = []
                        for j, panel in enumerate(panels):
                            if (out / "STOP").exists():
                                raise RuntimeError("STOP")
                            played = ask(proc, dict(ladder=panel, team=rows[i]["team"]))
                            lengths.append(streak(played))
                            count += len(played)
                            caps += sum(b["capped"] for b in played)
                            print(json.dumps([i, j, played]), file=log)
                        rows[i]["lengths"] = lengths
                        atomic(out / f"progress-{k}.json", dict(last=i, games=count))
            finally:
                proc.terminate()
        return count, caps

    with ThreadPoolExecutor(6) as pool:
        counts = list(pool.map(work, range(6)))
    atomic(
        out / "results.json",
        dict(
            meta,
            rows=analyze(rows),
            games=sum(c[0] for c in counts),
            caps=sum(c[1] for c in counts),
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "sim", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()

    def deadline(*_):
        raise TimeoutError("P27 deadline")

    signal.signal(signal.SIGALRM, deadline)
    signal.alarm(900)
    run(args.root, args.sim, args.out)
