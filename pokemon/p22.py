"""Fresh first-loss Tower evaluation of all five P21 policies."""

import argparse
import gzip
import hashlib
import json
import signal
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from pokemon.emerald_probe import WORKER, identity
from pokemon.overnight import HERE, ask, atomic, dump, revision
from pokemon.p18 import spread
from pokemon.p20 import ladder, streak
from pokemon.p20_tower import Tower
from pokemon.p21 import rosters
from pokemon.scale_audit import verify


def summarize(paths):
    verify(
        paths.shape == (6, 15, 16) and np.all((paths >= 0) & (paths <= 70)), "Invalid Tower paths"
    )
    change = spread((paths[1:] - paths[0]).mean(axis=1))

    def team_stats(x):
        return dict(
            starts=x.size,
            mean=float(x.mean()),
            silver=int((x >= 35).sum()),
            gold=int((x >= 70).sum()),
            best=int(x.max()),
        )

    return dict(
        change=change,
        learned=team_stats(paths[1:]),
        base=team_stats(paths[0]),
        rows=[
            dict(learned=team_stats(paths[1:, i]), base=team_stats(paths[0, i])) for i in range(15)
        ],
    )


def run(root, sim, weights, out):
    out.mkdir()
    models = json.loads(weights.read_bytes())
    verify(len(models) == 5, "Expected five networks")
    teams, labels = rosters()
    tower = Tower(root, 100)
    panels = [ladder(tower, k, prefix="P22") for k in range(16)]
    verify(len(teams) * len(panels) * (1 + len(models)) * 70 == 100800, "Budget")
    meta = dict(
        revision=revision(HERE),
        compiled=identity(sim)["compiled"],
        teams=labels,
        weights=hashlib.sha256(weights.read_bytes()).hexdigest(),
        cost=0,
        workers=8,
    )
    atomic(out / "manifest.json", meta)
    with gzip.open(out / "panels.json.gz", "wt") as f:
        json.dump(panels, f)

    def shard(k):
        with (
            subprocess.Popen(
                ["node", str(WORKER), str(sim.resolve())],
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                text=True,
            ) as proc,
            gzip.open(out / f"paths-{k}.jsonl.gz", "xt", compresslevel=1) as log,
        ):
            for start in (k, k + 8):
                for j, t in enumerate(teams):
                    for s, m in enumerate([None, *models]):
                        if (out / "STOP").exists():
                            raise RuntimeError("STOP")
                        played = ask(proc, dict(ladder=panels[start], team=t, model=m))
                        streak(played)
                        print(dump([s, j, start, played]), file=log)
                print("complete", start, flush=True)

    with ThreadPoolExecutor(8) as pool:
        list(pool.map(shard, range(8)))
    paths = np.full((6, 15, 16), -1)
    games = caps = 0
    for file in out.glob("paths-*.jsonl.gz"):
        with gzip.open(file) as f:
            for line in f:
                s, j, start, played = json.loads(line)
                verify(paths[s, j, start] == -1, "Duplicate path")
                paths[s, j, start] = streak(played)
                games += len(played)
                caps += int(played[-1]["capped"])
    report = dict(meta, **summarize(paths), games=games, caps=caps, paths=paths.tolist())
    atomic(out / "results.json", report)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for key in ("root", "sim", "weights", "out"):
        cli.add_argument("--" + key, type=Path, required=True)
    args = cli.parse_args()
    signal.alarm(600)
    run(args.root, args.sim, args.weights, args.out)
