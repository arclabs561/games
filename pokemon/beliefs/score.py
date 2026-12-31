"""How well sets of programs forecast new teams, beside the forecast that the evolution loop uses.

python -m pokemon.beliefs.score DATA OUT.json EVOLVE ARM=PROGRAMS[+MEMORY.json] ... -- RUN...

DATA is the folder that data.py wrote. PROGRAMS is a folder, or `none` for no programs at all, or
`today` for `forecast.py` in the folder EVOLVE. OUT.json gets each arm's log loss a battle at each
point of each run. `memory` writes what the battles of some runs taught:

python -m pokemon.beliefs.score memory DATA PROGRAMS MEMORY.json RUN...
"""

import json
import sys
from importlib import util
from pathlib import Path

import numpy as np

from pokemon.beliefs.model import (
    STEPS,
    Case,
    Fitter,
    Memory,
    World,
    chances,
    load,
    loss,
    pooled,
    programs,
)


def agreement(case: Case, chance: np.ndarray) -> float:
    """Rank correlation, over the new teams, of the wins forecast and the wins that came."""
    teams = np.unique(case.ask_who)
    said, came = (np.array([x[case.ask_who == i].mean() for i in teams]) for x in (chance, case.came))  # fmt: skip
    ranks = [np.array([(x < v).sum() + ((x == v).sum() - 1) / 2 for v in x]) for x in (said, came)]
    return (
        float(np.corrcoef(ranks[0], ranks[1])[0, 1]) if ranks[1].std() and ranks[0].std() else 0.0
    )


def cases(world: World, run: dict) -> list[Case]:
    rows = max(len(c["learn"]) for c in run["cuts"])
    rows += -rows % 2000  # so that most runs have the same shape
    return [Case(world, run, c["learn"], c["ask"], rows) for c in run["cuts"]]


def judge(fitter: Fitter, some: list[Case], steps: int = STEPS) -> list[dict[str, float]]:
    out = []
    for case in some:
        chance = chances(case, fitter.run(case, steps))
        out.append(dict(loss=loss(chance, case.came), rank=agreement(case, chance)))
    return out


def today(evolve: Path, case: Case) -> np.ndarray:
    """The chances by the loop's own forecast, given the same battles."""
    spec = util.spec_from_file_location("forecast", evolve / "forecast.py")
    assert spec and spec.loader
    module = util.module_from_spec(spec)
    spec.loader.exec_module(module)
    t, names = case.t, case.t.names
    as_members = lambda k: [  # noqa: E731
        dict(
            species=names["species"][t.species[k, j]],
            moves=[names["move"][x] for x in t.move[k, j]],
            **{p: names[p][getattr(t, p)[k, j]] for p in ("item", "ability", "nature")},
        )
        for j in range(6)
    ]
    ours = [dict(g=as_members(k)) for k in range(t.n)]
    humans = sorted(set(case.foe.tolist()) | set(case.ask_foe.tolist()))
    # A human team is a team like no other there, and its numbers count as the mean.
    theirs = {h: dict(g=[dict(species=f"{h}.{j}") for j in range(6)]) for h in humans}
    teams = {k: ours[k] for k in range(case.old)} | {-h - 1: x for h, x in theirs.items()}
    number = {id(x): t.numbers[k].tolist() for k, x in enumerate(ours)}
    kept = case.real > 0
    rows = list(zip(case.who[kept], case.foe[kept], case.won[kept], strict=True))
    # One player leads both sides, so whoever it is cancels out.
    battles = [(int(a), int(a), int(a), -int(h) - 1, float(w), 1) for a, h, w in rows]
    known = module.Forecast(battles, {0: [0]}, teams, None, lambda x: number.get(id(x)))
    number |= {id(x): t.numbers[: case.old].mean(0).tolist() for x in theirs.values()}
    new = np.unique(case.ask_who)
    mean, spread = known.parties([ours[k] for k in new] + [theirs[h] for h in humans])
    at = {("new", k): i for i, k in enumerate(new)}
    at |= {("human", h): len(new) + i for i, h in enumerate(humans)}
    a = np.array([at["new", k] for k in case.ask_who])
    b = np.array([at["human", h] for h in case.ask_foe])
    doubt = spread[a, a] + spread[b, b] - 2 * spread[a, b]
    luck = np.random.default_rng(0).normal(size=(200, 1))
    return (1 / (1 + np.exp(-(mean[a] - mean[b] + luck * np.sqrt(doubt))))).mean(0)


def main(data: Path, out: Path, evolve: Path, arms: list[str], names: list[str]) -> None:
    facts = json.loads((data / "facts.json").read_text())
    everyone = sorted(p.stem for p in data.glob("*.json") if p.stem != "facts")
    world = World(load(data, everyone), facts)  # the names in all teams, and no result
    asked = {n: cases(world, r) for n, r in zip(names, load(data, names), strict=True)}
    got = json.loads(out.read_text()) if out.exists() else {}
    for arm in arms:
        name, what = arm.split("=")
        folder, _, memory = what.partition("+")
        got[name] = {}
        if folder != "today":
            sources = {} if folder == "none" else programs(Path(folder))
            known: Memory = json.loads(Path(memory).read_text()) if memory else {}
            fitter = Fitter(sources, known)
        for n, some in asked.items():
            if folder == "today":
                said = [today(evolve, c) for c in some]
                got[name][n] = [dict(loss=loss(p, c.came), rank=agreement(c, p)) for p, c in zip(said, some, strict=True)]  # fmt: skip
            else:
                got[name][n] = judge(fitter, some)
            print(name, n, *(f"{x['loss']:.4f}/{x['rank']:.2f}" for x in got[name][n]), flush=True)
        out.write_text(json.dumps(got, indent=1))


def compare(got: dict, a: str, b: str) -> str:
    """How much less arm `a` loses than arm `b`, over runs."""
    lost = [np.mean([x["loss"] for x in got[b][n]]) - np.mean([x["loss"] for x in got[a][n]]) for n in got[a]]  # fmt: skip
    mean, error = np.mean(lost), np.std(lost, ddof=1) / len(lost) ** 0.5
    return f"{a} less {b}: {1000 * mean:+.1f} ± {1000 * error:.1f} thousandths a battle ({len(lost)} runs)"


if __name__ == "__main__":
    if sys.argv[1] == "memory":
        data = Path(sys.argv[2])
        facts = json.loads((data / "facts.json").read_text())
        everyone = sorted(p.stem for p in data.glob("*.json") if p.stem != "facts")
        world = World(load(data, everyone), facts)
        case = pooled(world, load(data, sys.argv[5:]))
        kept = Fitter(programs(Path(sys.argv[3]))).remember(case)
        Path(sys.argv[4]).write_text(json.dumps(kept))
        print({k: len(v) for k, v in kept.items()})
    else:
        at = sys.argv.index("--")
        main(*map(Path, sys.argv[1:4]), sys.argv[4:at], sys.argv[at + 1 :])
