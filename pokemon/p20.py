"""Paired first-loss tournaments on fresh Emerald Open Level schedules."""

import argparse
import gzip
import json
import random
import signal
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from pokemon.emerald_probe import WORKER, identity
from pokemon.national import team
from pokemon.overnight import HERE, ask, atomic, dump, revision, seed
from pokemon.p18 import spread, strip
from pokemon.p20_tower import Tower
from pokemon.scale_audit import verify


def ladder(tower, start, *, prefix="P20"):
    rng = random.Random(f"{prefix}-ladder-{start}")
    result = []
    for wins in range(0, 70, 7):
        for trainer, rival in tower.block(rng, wins):
            result.append(
                dict(
                    trainer=trainer,
                    rival=rival,
                    seed=seed(f"{prefix}-battle-{start}-{len(result)}"),
                    aiSeed=rng.getrandbits(32),
                )
            )
    verify([i + 1 for i, e in enumerate(result) if e["trainer"] == 1022] == [35, 70], "Brain dates")
    return result


def entrants(frozen):
    runs = json.loads(frozen.read_bytes())["runs"]
    verify(len(runs) == 15, "finalists")
    players = [
        dict(arm=r["arm"], seed=r["seed"], policy=label, team=strip(r["team"]), program=p)
        for r in runs
        for label, p in [("chosen", r["program"]), ("original", [])]
    ]
    data = json.loads((HERE / "results/p16.json").read_bytes())
    box = {int(i): m for i, m in data["builds"].items()}
    for n in ("Latios", "Metagross"):
        players.append(
            dict(arm=n, seed=0, policy="original", team=team(box, data["rows"][n], 100), program=[])
        )
    return players


def streak(played):
    verify(1 <= len(played) <= 70, "invalid path length")
    for j, b in enumerate(played):
        verify(b["winner"] in ("", "p1", "p2") and b["commands"], "missing battle")
        if b["capped"] or b["winner"] != "p1":
            verify(j == len(played) - 1, "played after loss")
            return j
    verify(len(played) == 70, "truncated winning path")
    return 70


def evaluate(rows):
    groups = {}
    for r in rows:
        groups.setdefault(r["arm"] + "-" + r["policy"], []).extend(r["lengths"])
    aggregate = {}
    for key, v in groups.items():
        aggregate[key] = dict(
            starts=len(v),
            mean=sum(v) / len(v),
            best=max(v),
            clears=[sum(n >= i for n in v) for i in range(0, 71, 7)],
            bosses=[[sum(n >= i - 1 for n in v), sum(n >= i for n in v)] for i in (35, 70)],
        )

    def matrix(policy):
        return np.asarray(
            [r["lengths"] for r in rows if r["arm"] == "structured" and r["policy"] == policy]
        )

    return aggregate, spread(matrix("chosen") - matrix("original"))


def run(root, sim, frozen, out):
    out.mkdir()
    tower = Tower(root, 100)
    players = entrants(frozen)
    panels = [ladder(tower, i) for i in range(64)]
    verify(len(players) * len(panels) * 70 == 143360, "maximum budget")
    meta = dict(
        revision=revision(HERE),
        pret=revision(root),
        sim=revision(sim),
        engine=identity(sim)["compiled"],
        level=100,
        workers=8,
        cost=0,
    )
    atomic(out / "manifest.json", dict(meta, players=players))
    with gzip.open(out / "panels.json.gz", "xt") as log:
        json.dump(panels, log)

    def play(i):
        rows = []
        with (
            subprocess.Popen(
                ["node", str(WORKER), str(sim.resolve())],
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                text=True,
            ) as proc,
            gzip.open(out / f"shard-{i}.jsonl.gz", "xt", compresslevel=1) as log,
        ):
            for k in range(i, 64, 8):
                for j, player in enumerate(players):
                    if (out / "STOP").exists():
                        raise RuntimeError("STOP")
                    played = ask(
                        proc, dict(ladder=panels[k], team=player["team"], program=player["program"])
                    )
                    n = streak(played)
                    rows.append((j, k, n, len(played), int(played[-1]["capped"])))
                    print(dump([j, k, played]), file=log)
                print(i, k, len(rows), flush=True)
        return rows

    with ThreadPoolExecutor(8) as pool:
        paths = sorted(v for shard in pool.map(play, range(8)) for v in shard)
    verify(
        [(j, k) for j, k, *_ in paths] == [(j, k) for j in range(32) for k in range(64)],
        "missing path",
    )
    for i, r in enumerate(players):
        r["lengths"] = [n for j, k, n, _, _ in paths if j == i]
    groups, primary = evaluate(players)
    atomic(
        out / "results.json",
        dict(
            meta,
            rows=players,
            groups=groups,
            primary=primary,
            games=sum(v[3] for v in paths),
            caps=sum(v[4] for v in paths),
            ranges=tower.ranges,
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("root", "sim", "frozen", "out"):
        parser.add_argument("--" + key, type=Path, required=True)
    args = parser.parse_args()
    signal.alarm(600)
    run(args.root, args.sim, args.frozen, args.out)
