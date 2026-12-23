"""P17. Evolve short battle programs while keeping the teams fixed."""

import argparse
import gzip
import json
import random
import signal
import subprocess
from pathlib import Path

import numpy as np

from pokemon.emerald_probe import WORKER, identity, schedule
from pokemon.national import team
from pokemon.overnight import HERE, ask, atomic, dump, revision
from pokemon.p12_panel import TowerPanel

WHEN = "always opening hurt healthy finish faster sand".split()
ACTION = "damage reliable power coverage knockout stab physical special".split()
TRAIN = ("Metagross", "Starmie")
TEST = ("Latias", "Kingdra")


def gene(rng):
    return rng.choice(WHEN), rng.choice(ACTION)


def breed(parents, rng, *, trace=None):
    left, right = rng.choices(parents, k=2)
    a, b = rng.randrange(len(left) + 1), rng.randrange(len(right) + 1)
    child = list(left[:a] + right[b:])[:5]
    if trace is not None:
        trace.update(left=left, right=right, cuts=[a, b], before=child.copy())
    i = rng.randrange(len(child) + 1)
    if child and i < len(child) and rng.random() < 0.3:
        action = "delete"
        child.pop(i)
    elif i < len(child) and rng.random() < 0.5:
        action = "replace"
        child[i] = gene(rng)
    else:
        action = "insert"
        child.insert(i, gene(rng))
    if trace is not None:
        trace.update(action=action, index=i, after=child[:5])
    return tuple(child[:5])


def summarize(rows):
    wins = np.array([[r[0] for r in row] for row in rows], dtype=int).reshape(6, 2, 128)
    gaps = wins[1:] - wins[0]
    rng = np.random.default_rng(0)
    # The two partner blocks use separate draws. Preserve each draw across players.
    means = []
    for _ in range(10000):
        paired = gaps[rng.integers(5, size=5)].mean(axis=0)
        means.append(np.take_along_axis(paired, rng.integers(128, size=(2, 128)), axis=1).mean())
    return dict(
        wins=wins.sum(axis=2).tolist(),
        difference=float(gaps.mean()),
        interval=np.quantile(means, [0.025, 0.975]).tolist(),
        opening_changes=[
            sum(a[1] != b[1] for a, b in zip(rows[0], r, strict=True)) for r in rows[1:]
        ],
    )


def run(root, sim, out):
    out.mkdir()
    data = json.loads((HERE / "results/p16.json").read_text())
    box = {int(i): v for i, v in data["builds"].items()}
    teams = {n: team(box, data["rows"][n], 100) for n in TRAIN + TEST}
    tower = TowerPanel(root, open_level=100)
    manifest = dict(
        revision=revision(HERE),
        compiled=identity(sim)["compiled"],
        teams=teams,
        train=TRAIN,
        test=TEST,
    )
    atomic(out / "manifest.json", manifest)
    games = caps = 0
    frozen = []
    with (
        subprocess.Popen(
            ["node", str(WORKER), str(sim.resolve())],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            text=True,
        ) as proc,
        gzip.open(out / "games.jsonl.gz", "xt") as log,
    ):

        def play(program, panel):
            nonlocal games, caps
            values = []
            for offset in range(0, len(panel), 32):
                batch = panel[offset : offset + 32]
                if games + len(batch) > 6000 or (out / "STOP").exists():
                    raise ValueError("Budget or stop")
                answers = ask(proc, dict(games=[dict(e, program=program) for e in batch]))
                if len(answers) != len(batch):
                    raise ValueError("Truncated panel")
                print(dump([program, batch, answers]), file=log)
                for a in answers:
                    games += 1
                    caps += int(a["capped"])
                    values.append(
                        (int(a["winner"] == "p1" and not a["capped"]), a["commands"][0][0])
                    )
            return values

        for seed in range(5):
            rng = random.Random(f"P17-evolve-{seed}")
            pop = [()] + [tuple(gene(rng) for _ in range(rng.randint(1, 5))) for _ in range(7)]
            for generation in range(4):
                panel = [
                    dict(e, team=teams[n])
                    for n in TRAIN
                    for e in schedule(tower, f"P17-train-{seed}-{generation}-{n}", 8)
                ]
                rng.shuffle(pop)
                ranked = sorted(
                    [(sum(v for v, _ in play(p, panel)), p) for p in pop],
                    key=lambda r: (-r[0], len(r[1])),
                )
                parents = [p for _, p in ranked[:4]]
                pop = parents + [breed(parents, rng) for _ in range(4)]
            frozen.append(parents[0])
        atomic(out / "frozen.json", frozen)
        panel = [
            dict(e, team=teams[n]) for n in TEST for e in schedule(tower, f"P17-test-{n}", 128)
        ]
        rows = [play(p, panel) for p in [(), *frozen]]
    result = dict(**manifest, programs=frozen, games=games, caps=caps, **summarize(rows))
    atomic(out / "results.json", result)
    print(dump(result))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("root", "sim", "out"):
        parser.add_argument("--" + key, type=Path, required=True)
    args = parser.parse_args()
    signal.alarm(120)
    run(args.root, args.sim, args.out)
