"""Frozen guided assignments versus random mutations with matched activity."""

import argparse
import itertools
import random
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from pathlib import Path

import numpy as np

from pokemon.frontier_setup import verified_inputs
from pokemon.overnight import HERE, ask, atomic, revision
from pokemon.p41 import Guard
from pokemon.p46 import trio
from pokemon.p49 import lineup
from pokemon.p53_report import read
from pokemon.p55 import digest
from pokemon.p61 import GENES, best, measure, score
from pokemon.teams_showdown import seed


def rng(*parts):
    return random.Random("-".join(map(str, ("P65", *parts))))


def founders(i):
    r = rng("founders", i)
    pop = [dict(genes=[0] * 10)]
    for _ in range(5):
        genes = [0] * 10
        for j in r.sample(range(10), 3):
            genes[j] = r.randint(1, 4)
        pop.append(dict(genes=genes))
    return pop


def breed(i, stage, previous, patch):
    masks = rng("cross", stage, i).choices([0, 1], k=40)
    out = {}
    counts = []
    for arm in ("guided", "random"):
        parents = best(previous[arm])
        pop = [dict(genes=previous[arm][p]["genes"], parents=[p]) for p in parents]
        for k in range(4):
            mask = masks[k * 10 : k * 10 + 10]
            inherited = [pop[p]["genes"][j] for j, p in enumerate(mask)]
            genes = inherited.copy()
            if arm == "guided":
                edits = {GENES.index(key): value for key, value in patch[k].items()}
                if len(edits) != 2 or any(
                    type(v) is not int or not 0 <= v <= 4 for v in edits.values()
                ):
                    raise ValueError("Invalid patch")
                for j, v in edits.items():
                    genes[j] = v
                counts.append(sum(a != b for a, b in zip(inherited, genes, strict=True)))
            else:
                r = rng("mutation", stage, i, k)
                loci = r.sample(range(10), 2)
                active = set(r.sample(loci, counts[k]))
                edits = {
                    j: r.choice([v for v in range(5) if v != genes[j]]) if j in active else genes[j]
                    for j in loci
                }
                for j, v in edits.items():
                    genes[j] = v
            changed = sum(a != b for a, b in zip(inherited, genes, strict=True))
            if changed != counts[k]:
                raise ValueError("Unmatched activity")
            pop.append(
                dict(
                    genes=genes,
                    parents=parents,
                    mask=mask,
                    inherited=inherited,
                    edits=edits,
                    changed=changed,
                )
            )
        out[arm] = pop
    return out


def bank(proc, i, stage):
    n = 256 if stage == 4 else 128
    sides = []
    for phase in [stage * 2 + 1, stage * 2 + 2]:
        pool = ask(proc, dict(pool=True, gen=3, seed=62000 + i, phase=phase))
        r = rng("draw", i, phase)
        unique = {}
        for _ in range(100000):
            t = lineup(pool, trio(r, pool))
            unique.setdefault(tuple(m["species"] for m in t), t)
            if len(unique) == n:
                break
        if len(unique) != n:
            raise ValueError("Insufficient trios")
        sides.append(list(unique.values()))
    return [
        dict(gen=3, team=t, rival=u, seed=seed(f"P65-game-{i}-{stage}-{j}"), reverse=flip)
        for j, (t, u) in enumerate(zip(*sides, strict=True))
        for flip in [False, True]
    ]


def summarize(rows):
    if [r["i"] for r in rows] != list(range(16)):
        raise ValueError("Missing searches")
    raw = np.array([[score(r["test"][a]) for a in ["random", "guided"]] for r in rows])
    d = raw[:, 1] - raw[:, 0]
    draws = np.random.default_rng(65).integers(16, size=(10000, 16))
    signs = np.array(list(itertools.product([-1, 1], repeat=16)))
    p = float(np.mean(abs(signs @ d) >= abs(d.sum())))
    interval = np.quantile(d[draws].mean(axis=1), [0.025, 0.975]).tolist()
    return dict(
        means=raw.mean(axis=0).tolist(),
        difference=float(d.mean()),
        interval=interval,
        p=p,
        middle=float(np.sort(d)[4:12].mean()),
        per_seed=d.tolist(),
        better=int((d > 0).sum()),
        worse=int((d < 0).sum()),
        tied=int((d == 0).sum()),
        caps={a: sum(r["test"][a].count("C") for r in rows) for a in ["random", "guided"]},
        advance=bool(d.mean() >= 0.02 and interval[0] > 0 and p < 0.05),
    )


def run(deps, out):
    started = time.monotonic()
    out.mkdir()
    _, sim, compiled = verified_inputs(deps)
    patches = read(HERE / "p61_proposals.json")
    if len(patches) != 3:
        raise ValueError("Three frozen batches required")
    sources = [
        "p65.py",
        "p61_worker.js",
        "p46.js",
        "generation_policy_v2.js",
        "universal_obs.js",
        "p61_proposals.json",
    ]
    hashes = {k: digest(HERE / k) for k in sources}
    manifest = dict(revision=revision(HERE), compiled=compiled, files=hashes, patches=patches)
    atomic(out / "manifest.json", manifest)
    histories = [[] for _ in range(16)]
    try:
        with ExitStack() as stack:

            def node(name):
                return stack.enter_context(
                    subprocess.Popen(
                        ["node", str(HERE / name), str(sim)],
                        stdin=subprocess.PIPE,
                        stdout=subprocess.PIPE,
                        text=True,
                    )
                )

            gen = node("universal_worker.js")
            procs = [node("p61_worker.js") for _ in range(6)]
            executor = stack.enter_context(ThreadPoolExecutor(6))
            guard = Guard([gen, *procs], out, max(1, 480 - (time.monotonic() - started)))
            stack.callback(guard.close)
            for stage in range(5):
                atomic(
                    out / "status.json", dict(stage=stage, phase="test" if stage == 4 else "train")
                )
                banks = []
                for i in range(16):
                    guard.check()
                    banks.append(bank(gen, i, stage))
                atomic(out / f"bank-{stage}.json", banks)

                def batch(k, stage=stage, banks=banks):
                    for i in range(k, 16, 6):
                        guard.check()
                        if stage == 4:
                            winners = {
                                a: histories[i][-1][a][best(histories[i][-1][a])[0]]["genes"]
                                for a in ["guided", "random"]
                            }
                            row = dict(
                                i=i,
                                winners=winners,
                                test={
                                    a: measure(procs[k], banks[i], g)["s"]
                                    for a, g in winners.items()
                                },
                            )
                        else:
                            pops = (
                                breed(i, stage, histories[i][-1], patches[stage - 1]["children"])
                                if stage
                                else {a: founders(i) for a in ["guided", "random"]}
                            )
                            for pop in pops.values():
                                for player in pop:
                                    guard.check()
                                    player.update(measure(procs[k], banks[i], player["genes"]))
                            row = dict(i=i, **pops)
                            histories[i].append(row)
                        atomic(out / f"{stage}-{i}.json", row)

                list(executor.map(batch, range(6)))
                guard.check()
                if stage == 3:
                    atomic(
                        out / "frozen.json",
                        [
                            {a: h[-1][a][best(h[-1][a])[0]]["genes"] for a in ["guided", "random"]}
                            for h in histories
                        ],
                    )
            if any(digest(HERE / k) != v for k, v in hashes.items()):
                raise ValueError("Source drift")
        rows = [dict(**read(out / f"4-{i}.json"), history=histories[i]) for i in range(16)]
        result = dict(
            **manifest,
            rows=rows,
            summary=summarize(rows),
            games=212992,
            seconds=time.monotonic() - started,
        )
        atomic(out / "p65.json", result)
        atomic(out / "status.json", dict(phase="complete"))
        return result
    except BaseException as e:
        atomic(out / "status.json", dict(phase="failed", reason=str(e)))
        raise


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--deps", type=Path, required=True)
    cli.add_argument("--out", type=Path, required=True)
    a = cli.parse_args()
    print(run(a.deps, a.out)["summary"])
