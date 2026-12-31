"""Many sets of programs at once: does trusting each by its record beat the best one?

python -m pokemon.beliefs.mix DATA OUT.json SETS_FOLDER RUN...

Each folder in SETS_FOLDER is one set of programs. Every set forecasts the new teams at each point of
each run, with a memory of the other half of the runs. Then, going through a run in order, the
forecasts are joined in a few ways that use only what had already come:

best      the one set that had lost least so far
equal     the plain mean of all chances
record    chances weighted by how likely each set found the battles so far, in this run alone

A weight costs no battles, so breeding programs has to beat `record` to be worth its trouble.
"""

import json
import sys
from pathlib import Path

import numpy as np

from pokemon.beliefs.model import Fitter, World, chances, load, loss, pooled, programs
from pokemon.beliefs.score import cases

FADE = 0.9  # how much a point counts at the next one, as teams change during a run


def joined(said: np.ndarray, came: list[np.ndarray]) -> dict[str, list[float]]:
    """Losses at each point. `said` is [set][point] of chances, one for each battle asked."""
    sets, points = len(said), len(came)
    lost = np.array([[loss(said[k][p], came[p]) for p in range(points)] for k in range(sets)])
    out: dict[str, list[float]] = dict(best=[], equal=[], record=[])
    past = np.zeros(sets)  # battles times loss, so minus the log likelihood
    for p in range(points):
        now = np.array([said[k][p] for k in range(sets)])
        out["best"].append(float(lost[int(past.argmin()), p]))
        out["equal"].append(loss(now.mean(0), came[p]))
        weight = np.exp(past.min() - past)
        out["record"].append(loss(weight @ now / weight.sum(), came[p]))
        past = FADE * past + len(came[p]) * lost[:, p]
    return out


def main(data: Path, out: Path, folder: Path, names: list[str]) -> None:
    facts = json.loads((data / "facts.json").read_text())
    everyone = sorted(p.stem for p in data.glob("*.json") if p.stem != "facts")
    world = World(load(data, everyone), facts)
    runs = load(data, names)
    half = len(runs) // 2
    halves = [(runs[:half], runs[half:]), (runs[half:], runs[:half])]
    said: dict[str, dict[str, list[np.ndarray]]] = {}
    came: dict[str, list[np.ndarray]] = {}
    for past, asked in halves:
        taught = pooled(world, past)
        some = {r["run"]: cases(world, r) for r in asked}
        came |= {n: [c.came for c in x] for n, x in some.items()}
        for path in sorted(p for p in folder.iterdir() if p.is_dir()):
            sources = programs(path)
            fitter = Fitter(sources, Fitter(sources).remember(taught))
            for n, x in some.items():
                said.setdefault(n, {})[path.name] = [chances(c, fitter.run(c)) for c in x]
            print(path.name, "done", flush=True)
    got: dict[str, dict[str, list[float]]] = {}
    for n, by_set in said.items():
        keys = sorted(by_set)
        ways = joined(np.array([by_set[k] for k in keys], object), came[n])
        alone = {k: [loss(p, c) for p, c in zip(by_set[k], came[n], strict=True)] for k in keys}
        for k, v in (alone | ways).items():
            got.setdefault(k, {})[n] = v
    out.write_text(json.dumps(got, indent=1))
    for k, v in sorted(got.items(), key=lambda x: np.mean(list(x[1].values()))):
        print(
            f"{k:10s} {np.mean(list(v.values())):.4f}", *(f"{np.mean(x):.4f}" for x in v.values())
        )


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:4]), sys.argv[4:])
