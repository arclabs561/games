"""Equal-budget population width pilot with fixed Damage players."""

import argparse
import hashlib
import random
import signal
import time
from contextlib import ExitStack
from pathlib import Path

import numpy as np

from pokemon.overnight import HERE, atomic, revision
from pokemon.p12_panel import TowerPanel
from pokemon.p12_run import Grid, evaluate, pin
from pokemon.p12_sampling import FairBox
from pokemon.race_store import Store
from pokemon.scale_bench import Fleet

WIDTHS = {64: 256, 256: 64, 1024: 16, 4096: 4}
ROUNDS = (16, 32, 64, 128)
CAP = 5 * 4 * (64 * 64 * 256 + 4 * 256 + 1024)


def entrants(box, parents, width, rng):
    """Keep half the field and reserve a quarter of new slots for random draws."""
    if not parents:
        return [box.draw(rng) for _ in range(width)]
    if len(parents) != width // 2:
        raise ValueError("Wrong survivor count")
    teams = list(parents)
    protected = width // 8
    teams.extend(box.draw(rng) for _ in range(protected))
    while len(teams) < width:
        parent = rng.choice(parents)
        if rng.random() < 0.5:
            child = box.change(parent, rng)
        else:
            neighborhood = rng.sample(parents, min(32, len(parents)))
            result = box.cross(parent, neighborhood, rng, {}, "random")
            child = result[0] if result else box.draw(rng)
        teams.append(child)
    return teams


def race(teams, play, label):
    """Retain first-round qualifiers, choose champion after all four stages."""
    active = list(range(len(teams)))
    random.Random(label + "-ties").shuffle(active)
    tie = {i: k for k, i in enumerate(active)}
    totals = [0] * len(teams)
    caps = [0] * len(teams)
    kept = []
    start = 0
    for n in ROUNDS:
        rows = play([teams[i] for i in active], start, n)
        if len(rows) != len(active) or any(len(row) != n for row in rows):
            raise ValueError("Incomplete selection grid")
        for i, row in zip(active, rows, strict=True):
            totals[i] += sum(b[0] for b in row)
            caps[i] += sum(b[1] for b in row)
        active.sort(key=lambda i: (-totals[i], tie[i]))
        if start == 0:
            kept = active[: len(active) // 2]
        if n != ROUNDS[-1]:
            active = active[: len(active) // 2]
        start += n
    return (
        [teams[i] for i in kept],
        teams[active[0]],
        dict(wins=totals, caps=caps, survivors=kept, winner=active[0]),
    )


def source():
    files = (Path(__file__), HERE.parent / "experiments/plans/P13.md")
    return pin() | {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in files}


def contrast(validation):
    if len(validation) != 5:
        raise ValueError("Expected five paired seeds")
    rates = {str(w): [r[str(w)]["wins"] / 1024 for r in validation] for w in WIDTHS}
    differences = np.array(rates["1024"]) - np.array(rates["64"])
    bootstrap = np.random.default_rng(0).choice(differences, (10000, 5)).mean(axis=1)
    return dict(
        paired=differences.tolist(),
        mean=float(differences.mean()),
        interval=np.percentile(bootstrap, [2.5, 97.5]).tolist(),
        rates={k: sum(v) / len(v) for k, v in rates.items()},
    )


def run(args):
    args.out.mkdir()
    code = source()
    started = time.monotonic()
    atomic(
        args.out / "manifest.json",
        dict(
            source=code,
            revision=revision(HERE),
            widths=WIDTHS,
            cap=CAP,
            workers=args.workers,
            emerald=revision(args.root),
            sim=revision(args.sim),
        ),
    )
    box, panel = FairBox(args.root), TowerPanel(args.root)
    store = Store(args.out / "checkpoints")
    step = logical = actual = 0
    frozen, validation = [], []
    with ExitStack() as stack:
        fleet = Fleet(args.sim, box, [], args.workers, stack)

        def grid(label, size):
            if source() != code or (args.out / "STOP").exists():
                raise RuntimeError("Source drift or stop requested")
            rng = random.Random(label + "-panel")
            return Grid(fleet, [panel.draw(rng) for _ in range(size)], label)

        def save(g, phase, **payload):
            nonlocal step, logical, actual
            step += 1
            logical += g.logical
            actual += g.actual
            if logical > CAP or actual > logical:
                raise RuntimeError("Budget exceeded")
            state = dict(
                step=step,
                phase=phase,
                logical=logical,
                simulated=actual,
                elapsed=time.monotonic() - started,
            )
            store.commit(
                step,
                state,
                dict(phase=phase, panel=g.panel, traces=g.traces, label=g.label, **payload),
            )
            atomic(args.out / "progress.json", state)

        for seed in range(1, 6):
            champions = {}
            for width, generations in WIDTHS.items():
                parents, sampled = [], []
                for gen in range(1, generations + 1):
                    label = f"P13-search-{seed}-{gen}"
                    teams = entrants(
                        box, parents, width, random.Random(f"P13-proposals-{seed}-{width}-{gen}")
                    )
                    g = grid(label, sum(ROUNDS))
                    parents, winner, result = race(teams, g.play, label)
                    if gen % (generations // 4) == 0:
                        sampled.append(winner)
                    save(
                        g,
                        "selection",
                        seed=seed,
                        width=width,
                        generation=gen,
                        teams=teams,
                        result=result,
                    )
                champions[str(width)] = sampled
            g = grid(f"P13-rerank-{seed}", 256)
            names = list(champions)
            rows = g.play([t for name in names for t in champions[name]], 0, 256)
            order = list(range(4))
            random.Random(f"P13-rerank-{seed}-tie").shuffle(order)
            finalists = {
                name: champions[name][max(order, key=lambda i: sum(b[0] for b in rows[j * 4 + i]))]
                for j, name in enumerate(names)
            }
            frozen.append(finalists)
            save(g, "rerank", finalists=finalists)
        atomic(args.out / "finalists.json", frozen)
        for seed, finalists in enumerate(frozen, 1):
            g = grid(f"P13-validation-{seed}", 1024)
            validation.append(evaluate(g, finalists))
            save(g, "validation", scores=validation[-1])
    if logical != CAP or source() != code:
        raise RuntimeError("Incomplete budget")
    atomic(
        args.out / "results.json",
        dict(
            validation=validation,
            logical=logical,
            simulated=actual,
            saved=logical - actual,
            elapsed=time.monotonic() - started,
            **contrast(validation),
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("root", "sim", "out"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--workers", type=int, choices=range(1, 15), default=14)
    args = parser.parse_args()

    def timeout(*_):
        raise TimeoutError("P13 exceeded 24 hours")

    signal.signal(signal.SIGALRM, timeout)
    signal.alarm(86400)
    run(args)
